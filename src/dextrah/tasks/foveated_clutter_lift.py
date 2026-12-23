"""The clutter lift from a foveated camera: the policy sees a foveated image and moves its gaze.

The task is the instructed clutter lift (``InstructedClutterLiftTask``). The policy's action
gains a trailing gaze part, which turns a fixed camera's retina in software, and its
observation is a frozen encoder's tokens of its foveated image, the gaze and the
instruction's place in the task's vocabulary, which is how it learns which object to pick. A
teacher labels the gaze action that looks at the target.

Training traces the retina in the simulator. A deployed camera sends its lens's whole frame
instead, on the sim plant: the policy process samples the foveated image out of
it at the gaze it published (``RetinaSamplerNode``), and takes the episode's instruction,
beside the standard robot's fabric process. The lens camera and the sampler stand in for the
traced camera (``engine.stand_in``): training renders no lens frame, and a deployment never
traces the retina. The sim keeps the lens camera and the node that draws the instruction.
The gaze's teacher labels training's gaze from the traced camera's mount and does not run
on a plant.

The task with touch is a program of its own (``TactileFoveatedClutterLiftTask``): its policy
also reads the hand's TacMap maps of every object of its env, under PhysX alone.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from dex_tensors import engine

from dextrah.nodes.camera_rig import (
    CameraStreamCfg,
    NoCameraMaskCfg,
    RobotBaseCameraParentCfg,
    resolve_camera_rig,
)
from dextrah.nodes.delay import ring_capacity
from dextrah.nodes.frozen_vision_encoder import FoveatedEncoderNodeCfg
from dextrah.nodes.gaze import (
    GAZE_ACTION_DIM,
    GazeActionSplitNodeCfg,
    GazeTeacherNodeCfg,
    SoftwareGazeNodeCfg,
)
from dextrah.nodes.retina_sampler import RetinaSamplerNodeCfg
from dextrah.nodes.scene.camera import NEAR_CLIP_M
from dextrah.nodes.scene.foveated_camera import FoveatedCameraSourceNodeCfg
from dextrah.program.bases import Info
from dextrah.program.contract import AUX, PORT, raw_image_port
from dextrah.program.registry import register_program_builder
from dextrah.robots import robot_cell
from dextrah.sensors.camera_params import fixed_camera_params
from dextrah.sensors.foveated import fovi_camera_calibration, retina_field_radius_deg
from dextrah.sensors.retina_sampler import require_pool_res_mult

from .clutter_lift import CameraView, InstructedClutterLiftTask
from .clutter_touch import ClutterTouch
from .deploy_plan import deployment_build

# The foveated image's name among training's aux images.
FOVEATED = "foveated"
# The lens camera's stream: a deployment carries it on its raw image port (``raw_image_port``).
LENS = "left"

if TYPE_CHECKING:
    from dex_tensors.engine import Program, ProgressiveStatefulNode, Ref

    from dextrah.envs.dex_program_env import DexProgramEnv
    from dextrah.program.obs_layout import RoleObs

FOVEATED_CLUTTER_LIFT_PROGRAM = "foveated_clutter_lift"
TACTILE_FOVEATED_CLUTTER_LIFT_PROGRAM = "tactile_foveated_clutter_lift"


class FoveatedClutterLiftTask(InstructedClutterLiftTask):
    """The clutter lift with a foveated camera, a software gaze, the gaze's teacher and the
    episode's instruction."""

    def __init__(self, env: DexProgramEnv, obs: RoleObs) -> None:
        cfg = env.cfg
        if cfg.non_robot_action_dim() != GAZE_ACTION_DIM:
            raise ValueError(
                f"{type(self).__name__} takes a gaze action of {GAZE_ACTION_DIM} beyond the "
                f"robot's; the cfg declares {cfg.non_robot_action_dim()}"
            )
        camera = cfg.foveated_camera
        require_pool_res_mult(
            camera.pool_res_mult, pool_enabled=camera.pool_enabled or camera.pool_enabled_deploy
        )
        key = "env.foveated_camera"
        if ring_capacity(key, tuple(camera.delay_steps), tuple(camera.delay_fraction), ()):
            raise ValueError(
                f"{key}.delay_steps / delay_fraction: a robot samples the foveated image out "
                "of its newest lens frame at the gaze as it stands, which a ring of images "
                "traced at past gazes does not reproduce; the task takes (0, 0) and (0.0, 0.0), "
                f"got {tuple(camera.delay_steps)} and {tuple(camera.delay_fraction)}"
            )
        if camera.clipping_range[0] != NEAR_CLIP_M:
            raise ValueError(
                f"{key}.clipping_range: a deployment renders the lens through a fixed "
                f"camera, whose near plane is {NEAR_CLIP_M} m; the task takes that near, got "
                f"{camera.clipping_range[0]}"
            )
        super().__init__(env, obs)

    def build_view(self, env: DexProgramEnv) -> CameraView:
        cfg = env.cfg
        camera, gaze = cfg.foveated_camera, cfg.gaze
        cell = robot_cell(env.profile.cfg.name)
        # The lens and the mount are the cell's: its camera's measured K, distortion and pose.
        mount = fixed_camera_params(cell.cameras[camera.camera])
        camera_model = fovi_camera_calibration(mount)
        field_radius_deg = retina_field_radius_deg(camera_model)
        self.gaze = SoftwareGazeNodeCfg(
            step_size=gaze.step_size,
            gaze_limit=gaze.gaze_limit,
            step_dt=cfg.sim.dt * cfg.decimation,
            field_radius_deg=field_radius_deg,
        ).make(gaze_action=self.action_split.gaze_action)
        # Training traces the retina at the gaze in the simulator.
        self.foveated_camera = FoveatedCameraSourceNodeCfg(
            name=camera.camera,
            pos=mount.pos,
            quat_xyzw=mount.quat_xyzw,
            camera_model=camera_model,
            cmf_a_deg=camera.cmf_a_deg,
            foveated_res=camera.foveated_res,
            pool_enabled=camera.pool_enabled,
            pool_res_mult=camera.pool_res_mult,
            clipping_range=tuple(camera.clipping_range),
            rand_pos_range_m=camera.rand_pos_range_m,
            rand_rot_range_deg=camera.rand_rot_range_deg,
            renderer_cfg=cfg.renderer_cfg,
        ).make(env, refresh_on=self.sim_tick.tick, gaze_angles_deg=self.gaze.gaze_angles_deg)
        # A deployment's camera is the cell's, sending its lens's whole frame, which the policy
        # process samples at the gaze; training reads the traced image in the sampler's place.
        height, width = camera_model["image_size"]
        lens_rig = resolve_camera_rig(
            env.profile.cfg.name,
            {
                LENS: CameraStreamCfg(
                    camera=camera.camera,
                    fabric_obstacle=False,
                    parent=RobotBaseCameraParentCfg(),
                    pair_with=None,
                    img_width=width,
                    img_height=height,
                    data_types=("rgb",),
                    flip="none",
                    depth_clip_far=camera.clipping_range[1],
                    mask=NoCameraMaskCfg(),
                    rand_rot_range_deg=camera.rand_rot_range_deg,
                    rand_pos_range_m=camera.rand_pos_range_m,
                    # the mount draw training's traced camera makes, in the same env frame
                    mount_jitter="env_fixed_axes",
                    delay_steps=tuple(camera.delay_steps),
                    delay_fraction=tuple(camera.delay_fraction),
                    pair_skew_fraction=(0.0, 0.0),
                )
            },
            fabric_camera_mounts=(),
            renderer_cfg=cfg.renderer_cfg,
        )
        res = camera.foveated_res
        with engine.stand_in(
            serves=self.foveated_camera.img_foveated_raw, shape=(res, res, 3), dtype=torch.uint8
        ) as scope:
            (lens,) = lens_rig.make_cameras(env, tick=self.sim_tick, articulation=None).values()
            lens_frame = getattr(lens, raw_image_port(LENS))
            self.retina_sampler = RetinaSamplerNodeCfg(
                camera_model=camera_model,
                cmf_a_deg=camera.cmf_a_deg,
                foveated_res=res,
                pool_enabled=camera.pool_enabled_deploy,
                pool_res_mult=camera.pool_res_mult,
            ).make(frame=lens_frame, gaze_angles_deg=self.gaze.gaze_angles_deg)
            scope.substitute(self.retina_sampler.img_foveated_raw)
        encoder = cfg.frozen_vision_encoder
        frozen_vision_encoder = FoveatedEncoderNodeCfg(
            weights=encoder.weights,
            retina_fov_deg=2.0 * field_radius_deg,
            cmf_a_deg=camera.cmf_a_deg,
            foveated_res=camera.foveated_res,
            patch_size=encoder.patch_size,
            embed_dim=encoder.embed_dim,
            compile=encoder.compile,
        ).make(foveated_image=self.retina_sampler.img_foveated_raw)
        self.gaze_teacher = GazeTeacherNodeCfg(
            camera_model=camera_model,
            field_radius_deg=field_radius_deg,
            step_size=gaze.step_size,
            gaze_limit=gaze.gaze_limit,
        ).make(
            env,
            target_pos=self.obj.object_root_pos,
            camera_transform=self.foveated_camera.camera_transform,
            gaze_angles_deg=self.gaze.gaze_angles_deg,
        )
        return CameraView(
            camera=lens,
            raw_image=lens_frame,
            record=lens_rig.camera_record(LENS),
            image_name=FOVEATED,
            image=self.retina_sampler.img_foveated_raw,
            encoder=frozen_vision_encoder,
        )

    def policy_outputs(self) -> dict[str, Ref]:
        return {
            **super().policy_outputs(),
            PORT.GAZE_STATE: self.gaze.gaze_state,
            # where the policy samples its next foveated image
            PORT.GAZE_ANGLES_DEG: self.gaze.gaze_angles_deg,
        }

    def robot_actions(self, robot_action_dim: int) -> Ref:
        self.action_split = GazeActionSplitNodeCfg(robot_action_dim=robot_action_dim).make(
            action=self.policy_actions
        )
        return self.action_split.robot_action

    def pre_physics_step(self, actions: torch.Tensor) -> None:
        super().pre_physics_step(actions)
        # The gaze moves before the step's frames render, so the policy's next view is sampled
        # where this action put the retina.
        self.gaze.step()
        self.foveated_camera.set_gaze(self.gaze.gaze_angles_deg)

    def observation_channels(self) -> dict[str, tuple[object, str]]:
        return {**super().observation_channels(), "gaze_state": (self.gaze, "gaze_state")}

    def get_observations(
        self,
    ) -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, torch.Tensor]]:
        obs, extras = super().get_observations()
        return obs, {
            **extras,
            AUX.GAZE_TEACHER_ACTION: self.gaze_teacher.gaze_teacher_action,
            AUX.GAZE_TEACHER_VALID: self.gaze_teacher.gaze_teacher_valid,
        }

    def expected_steps(self) -> dict[ProgressiveStatefulNode, int]:
        return {**super().expected_steps(), self.gaze: 1}


class TactileFoveatedClutterLiftTask(ClutterTouch, FoveatedClutterLiftTask):
    """The foveated clutter lift with touch."""


@register_program_builder(FOVEATED_CLUTTER_LIFT_PROGRAM)
def build_foveated_clutter_lift_program(env: DexProgramEnv, obs: RoleObs) -> Program:
    """Build the foveated clutter lift with the task's cell and role layouts."""
    cfg = env.cfg
    with engine.build(
        FOVEATED_CLUTTER_LIFT_PROGRAM,
        profile=env.profile,
        info=Info(cfg.scene.num_envs, cfg.sim.device),
        deploy=deployment_build(cfg),
    ) as graph:
        task = FoveatedClutterLiftTask(env, obs)
        task.deployment_plan = task.robot_plan()
    return task.program(graph)


@register_program_builder(TACTILE_FOVEATED_CLUTTER_LIFT_PROGRAM)
def build_tactile_foveated_clutter_lift_program(env: DexProgramEnv, obs: RoleObs) -> Program:
    """Build the foveated clutter lift with touch, with the task's cell and role layouts."""
    cfg = env.cfg
    with engine.build(
        TACTILE_FOVEATED_CLUTTER_LIFT_PROGRAM,
        profile=env.profile,
        info=Info(cfg.scene.num_envs, cfg.sim.device),
        deploy=deployment_build(cfg),
    ) as graph:
        task = TactileFoveatedClutterLiftTask(env, obs)
        task.deployment_plan = task.robot_plan()
    return task.program(graph)
