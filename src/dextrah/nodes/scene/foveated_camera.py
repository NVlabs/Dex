"""The foveated camera source: a fixed camera whose retina the gaze turns in software.

The retina is where the camera samples the scene: sparse directions, densest at the gaze.
What the camera publishes is the foveated image: those samples laid out as a square image,
the layout a visual cortex gives the retina's samples.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
from dex_tensors.engine import NodeCfg, OutTensor, Ref

from dextrah.compat.isaaclab_cfg import RendererCfg
from dextrah.geometry.transforms import base_to_env_pose_xyzw
from dextrah.physics.reads import isaaclab_array_to_torch
from dextrah.sensors.foveated import (
    RETINA_FOV_TYPE,
    RETINA_RADIUS_NORM,
    RETINA_STYLE,
    RETINAL_WINDOW_SIDE,
    FisheyeCalibration,
)
from dextrah.sensors.retina_sampler import require_pool_res_mult

from .camera import CAMERA_SIMS, CameraSim, ImageSourceNode, jittered_mount_poses
from .sim_io import live_scene_entity, resolve_sim_io

if TYPE_CHECKING:
    from isaaclab_fovi.sensors import FoveatedCamera

    from dextrah.envs.dex_program_env import DexProgramEnv


def read_foveated_image(
    camera: FoveatedCamera, foveated_image: torch.Tensor, *, frame_requested: bool
) -> None:
    """Copy the camera's current frame into ``foveated_image`` when a frame is asked for.

    Reading the camera renders it. On a step that asks for no camera frame (a control
    between a chunked policy's looks) the last one is kept, so a reader of the foveated image
    there, such as a video recorder, costs no render.

    Args:
        camera: The foveated camera sensor.
        foveated_image: The published frames, shape (num_envs, res, res, 3) uint8, written
            in place.
        frame_requested: Whether this step's frame is read.
    """
    if frame_requested:
        foveated_image.copy_(isaaclab_array_to_torch(camera.data.output["rgb"])[..., :3])


class FoveatedCameraSourceNode(ImageSourceNode):
    """One fixed foveated camera per env, mounted near a pose in the robot base frame.

    The camera samples the scene through a retina whose sample density falls off from the
    gaze and publishes the samples as a square foveated image. The gaze, ``gaze_angles_deg``
    (num_envs, 2), (tilt, pan) [deg] from the optical axis with up and left positive, turns
    the retina inside the fixed lens's field of view without moving the camera. The task
    turns the retinas each step (``set_gaze``); a reset reads the gaze itself, puts the reset
    envs' retinas on the optical axis, where the gaze's own reset rests, and remounts their
    cameras at a fresh draw around the nominal pose. Samples the lens cannot see at the
    current gaze are zero.

    The sensor traces one ray per sample, or with its pooling on (``pool_enabled``) a retina
    ``pool_res_mult`` times as dense per side that it averages onto the foveated image. It
    runs in training only: a deployed camera sends its lens's whole frame, which the policy
    process samples through the same retina (``dextrah.nodes.retina_sampler``).

    Outputs: ``img_foveated_raw`` (num_envs, res, res, 3) uint8 and ``camera_transform``
    (num_envs, 7), the ungazed optical frame's world position and orientation (x, y, z, w).

    The sensor comes from ``sim_io`` (a ``CameraSim``; None = the backend's, ``CAMERA_SIMS``).
    """

    post_clone_setup = False  # the camera prim is a template, cloned per env
    # A reset writes no frame, so a refresh pending from the last step survives it.
    refresh_after_reset = True

    def __init__(
        self,
        cfg: FoveatedCameraSourceNodeCfg,
        env: DexProgramEnv,
        *,
        gaze_angles_deg: Ref,
        sim_io: CameraSim | None = None,
    ) -> None:
        self.env = env
        self.gaze_angles_deg = gaze_angles_deg
        self.img_foveated_raw = OutTensor()
        self.camera_transform = OutTensor()
        self._sim_io = resolve_sim_io(type(self).__name__, sim_io, CameraSim, CAMERA_SIMS, env)
        self._sensor_key = f"foveated_camera_{cfg.name}"
        self._spawn_path = f"/World/envs/env_0/Camera_{cfg.name}"
        self._setup_done = False

    @property
    def sensor(self) -> FoveatedCamera:
        """The camera sensor (Newton's visual randomization writes through its renderer)."""
        return self._camera

    def _env_pose(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The mount's position (3,) and orientation (4,), xyzw, in the env frame."""
        profile = self.env.profile.cfg
        return base_to_env_pose_xyzw(
            torch.tensor(self.cfg.pos, dtype=torch.float64),
            torch.tensor(self.cfg.quat_xyzw, dtype=torch.float64),
            torch.tensor(profile.robot_base_pos, dtype=torch.float64),
            torch.tensor(profile.robot_base_rot, dtype=torch.float64),
        )

    def setup_scene(self) -> None:
        """Author the camera's prototype in env 0 and register its sensor with the scene: one
        ray per retinal sample."""
        import isaaclab.sim as sim_utils
        from isaaclab_fovi.sensors import FoveatedCameraCfg

        cfg = self.cfg
        position, quat_xyzw = self._env_pose()
        camera_cfg = FoveatedCameraCfg(
            prim_path=f"/World/envs/env_.*/Camera_{cfg.name}",
            update_period=0.0,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(clipping_range=cfg.clipping_range),
            offset=FoveatedCameraCfg.OffsetCfg(
                pos=tuple(position.tolist()), rot=tuple(quat_xyzw.tolist()), convention="ros"
            ),
            camera_model=cfg.camera_model,
            cmf_a_deg=cfg.cmf_a_deg,
            foveated_res=cfg.foveated_res,
            foveated_style=RETINA_STYLE,
            fov_type=RETINA_FOV_TYPE,
            radius_norm=RETINA_RADIUS_NORM,
            retinal_window_reference_side=RETINAL_WINDOW_SIDE,
            retinal_window_fraction=1.0,
            mask_to_sensor_fov=True,
            pool_enabled=cfg.pool_enabled,
            pool_res_mult=cfg.pool_res_mult,
            pool_k=None,  # each sample's own block of the denser retina
            pool_mode="avg",
            renderer_cfg=cfg.renderer_cfg,
        )
        camera_cfg.spawn.spawn_path = self._spawn_path
        self._camera = self._sim_io.make_sensor(self, camera_cfg)
        self.env.scene.sensors[self._sensor_key] = self._camera

    def bind_scene(self) -> None:
        """Swap path: reuse the live sensor, whose render products belong to the stage."""
        self._camera = live_scene_entity(self.env, "sensors", self._sensor_key, type(self).__name__)

    def clone_groups(self) -> list[tuple[list[str], str]]:
        return [([self._spawn_path], f"/World/envs/env_{{}}/Camera_{self.cfg.name}")]

    def _ensure_setup(self) -> None:
        """First-reset allocation: the frame buffer, the gaze buffer and the mount's pose."""
        if self._setup_done:
            return
        num_envs, device, res = self.info.num_envs, self.info.device, self.cfg.foveated_res
        position, quat_xyzw = self._env_pose()
        self._rows = torch.arange(num_envs, device=device)
        self._nominal_pos_w = self.env.scene.env_origins + position.to(device, torch.float32)
        self._nominal_quat_xyzw = quat_xyzw.to(device, torch.float32)
        self.camera_transform = torch.cat(
            (self._nominal_pos_w, self._nominal_quat_xyzw.expand(num_envs, 4)), dim=1
        )
        self.img_foveated_raw = torch.zeros(num_envs, res, res, 3, dtype=torch.uint8, device=device)
        # The camera records one launch per gaze buffer, so every step writes into this one.
        self._gaze_angles_deg = torch.zeros(num_envs, 2, device=device)
        self._setup_done = True

    def adopt(self) -> None:
        """Swap-continuity seed, for a mount no reset moves: its transform is the nominal one.

        Raises:
            RuntimeError: The mount is jittered. The live cameras keep the outgoing program's
                mounts, which nothing here reads back, so the published transform would not be
                the prims'.
        """
        if self.cfg.rand_pos_range_m > 0.0 or self.cfg.rand_rot_range_deg > 0.0:
            raise RuntimeError(
                f"FoveatedCameraSourceNode.adopt() ({self.cfg.name!r}): the live mounts of a "
                "jittered camera are not read back. Swap with env_state='reset' on this graph."
            )
        self._ensure_setup()

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Remount the reset envs' cameras and turn every retina to the current gaze, the
        reset envs' to the optical axis."""
        self._ensure_setup()
        if env_ids is None:
            env_ids = self._rows
        # A reset gaze rests on the optical axis. Stated here too, because a sim that runs
        # apart from the gaze (a deployment's plant) still holds its last command for it.
        gaze_angles_deg = self.gaze_angles_deg.clone()
        gaze_angles_deg[env_ids] = 0.0
        # Before the remount: a renderer that holds the gaze in the camera's pose writes it
        # onto the new mount.
        self.set_gaze(gaze_angles_deg)
        position, quat_xyzw = jittered_mount_poses(
            self._nominal_pos_w[env_ids],
            self._nominal_quat_xyzw,
            self.cfg.rand_pos_range_m,
            self.cfg.rand_rot_range_deg,
        )
        self.camera_transform[env_ids, :3] = position
        self.camera_transform[env_ids, 3:] = quat_xyzw
        self._camera.set_world_poses(
            positions=position, orientations=quat_xyzw, env_ids=env_ids, convention="ros"
        )

    def refresh(self) -> None:
        # The image is the tensor setup assigned in place of its OutTensor declaration.
        image = cast(torch.Tensor, self.img_foveated_raw)
        read_foveated_image(self._camera, image, frame_requested=self._capture_images)

    def set_gaze(self, gaze_angles_deg: torch.Tensor) -> None:
        """Turn every env's retina to (tilt, pan) [deg] from the optical axis.

        Args:
            gaze_angles_deg: Up and left positive, shape (num_envs, 2).
        """
        self._gaze_angles_deg.copy_(gaze_angles_deg)
        self._camera.set_gaze_angles(self._gaze_angles_deg)


@dataclass(kw_only=True)
class FoveatedCameraSourceNodeCfg(NodeCfg):
    class_type = FoveatedCameraSourceNode
    name: str
    # The optical frame (x right, y down, z forward) in the robot base frame [m], xyzw.
    pos: tuple[float, float, float]
    quat_xyzw: tuple[float, float, float, float]
    camera_model: FisheyeCalibration  # the physical lens the retina looks through
    cmf_a_deg: float  # the cortical magnification constant [deg]; smaller foveates harder
    foveated_res: int  # the foveated image's side [samples]
    # The sensor's own pooling keys (``isaaclab_fovi``'s ``FoveatedCameraCfg``), passed to it
    # as stated. With pooling on, the retina is traced at ``pool_res_mult`` times the foveated
    # image's side and each block of that many samples a side averaged onto one of its
    # samples, which smooths what one ray per sample aliases; off, it is traced once.
    pool_enabled: bool
    pool_res_mult: int
    clipping_range: tuple[float, float]  # near and far [m]
    # Each reset moves the mount by up to this far along each axis [m] and turns it by up
    # to this much about each axis [deg], off the nominal pose.
    rand_pos_range_m: float
    rand_rot_range_deg: float
    renderer_cfg: RendererCfg

    def __post_init__(self) -> None:
        super().__post_init__()
        for name in ("rand_pos_range_m", "rand_rot_range_deg"):
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name} must not be negative, got {getattr(self, name)}.")
        if not self.cmf_a_deg > 0.0:
            raise ValueError(f"cmf_a_deg must be positive, got {self.cmf_a_deg}.")
        if self.foveated_res <= 0:
            raise ValueError(f"foveated_res must be positive, got {self.foveated_res}.")
        require_pool_res_mult(self.pool_res_mult, pool_enabled=self.pool_enabled)
        near, far = self.clipping_range
        if not 0.0 < near < far:
            raise ValueError(f"clipping_range must be 0 < near < far, got {self.clipping_range}.")
