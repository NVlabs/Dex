"""The clutter lift from a fixed camera's whole image: the policy sees every pixel the cell's
camera renders, and nothing moves its view.

The task is the instructed clutter lift (``InstructedClutterLiftTask``) with the robot's
action alone. The policy observes a frozen standard DINOv3's tokens of the camera's whole
image and the instruction's place in the task's vocabulary, which is how it learns which
object to pick. It is the foveated clutter lift's counterpart without a retina or a gaze.

The task deploys on the sim plant: its policy process takes the camera's frame and the
episode's instruction, beside the standard robot's fabric process. The sim keeps the camera
and the node that draws the instruction.

The task with touch is a program of its own (``TactileFixedCameraClutterLiftTask``): its
policy also reads the hand's TacMap maps of every object of its env, under PhysX alone.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from dex_tensors import engine

from dextrah.nodes.camera_rig import NoCameraMaskCfg, camera_delay_cfgs
from dextrah.nodes.frozen_vision_encoder import ImageEncoderNodeCfg
from dextrah.program.bases import Info
from dextrah.program.contract import raw_image_port
from dextrah.program.registry import register_program_builder

from .clutter_lift import CameraView, InstructedClutterLiftTask
from .clutter_touch import ClutterTouch
from .deploy_plan import deployment_build

if TYPE_CHECKING:
    from dex_tensors.engine import Program

    from dextrah.envs.dex_program_env import DexProgramEnv
    from dextrah.nodes.camera_rig import CameraStreamCfg
    from dextrah.program.obs_layout import RoleObs

FIXED_CAMERA_CLUTTER_LIFT_PROGRAM = "fixed_camera_clutter_lift"
TACTILE_FIXED_CAMERA_CLUTTER_LIFT_PROGRAM = "tactile_fixed_camera_clutter_lift"


def whole_image_stream(cameras: dict[str, CameraStreamCfg]) -> tuple[str, CameraStreamCfg]:
    """The one camera stream whose frame the encoder reads as rendered.

    Returns:
        The stream's name and its cfg.

    Raises:
        ValueError: ``cameras`` is not one stream, or the stream renders anything but RGB, is
            flipped, masked or delayed: the task builds no node that would apply those.
    """
    if len(cameras) != 1:
        raise ValueError(
            f"the fixed-camera clutter lift reads one camera stream; cfg.cameras declares "
            f"{sorted(cameras)}"
        )
    ((name, stream),) = cameras.items()
    refused = {
        "data_types": tuple(stream.data_types) != ("rgb",),
        "flip": stream.flip != "none",
        "mask": not isinstance(stream.mask, NoCameraMaskCfg),
        "delay_steps / delay_fraction": bool(camera_delay_cfgs(cameras)),
    }
    wrong = [field for field, is_wrong in refused.items() if is_wrong]
    if wrong:
        raise ValueError(
            f"camera stream {name!r}: the encoder reads the camera's RGB frame as rendered, so "
            f"it takes data_types ('rgb',), flip 'none', no mask and no delay; {wrong} differ"
        )
    return name, stream


class FixedCameraClutterLiftTask(InstructedClutterLiftTask):
    """The clutter lift with a fixed camera's whole image and the episode's instruction."""

    def build_view(self, env: DexProgramEnv) -> CameraView:
        cfg = env.cfg
        name, stream = whole_image_stream(cfg.cameras)
        (camera,) = self.camera_rig.make_cameras(
            env, tick=self.sim_tick, articulation=None
        ).values()
        raw_image = getattr(camera, raw_image_port(name))
        encoder = cfg.frozen_vision_encoder
        frozen_vision_encoder = ImageEncoderNodeCfg(
            weights=encoder.weights,
            img_height=stream.img_height,
            img_width=stream.img_width,
            patch_size=encoder.patch_size,
            embed_dim=encoder.embed_dim,
            compile=encoder.compile,
        ).make(image=raw_image)
        return CameraView(
            camera=camera,
            raw_image=raw_image,
            record=self.camera_rig.camera_record(name),
            image_name=name,
            image=raw_image,
            encoder=frozen_vision_encoder,
        )


class TactileFixedCameraClutterLiftTask(ClutterTouch, FixedCameraClutterLiftTask):
    """The fixed-camera clutter lift with touch."""


@register_program_builder(FIXED_CAMERA_CLUTTER_LIFT_PROGRAM)
def build_fixed_camera_clutter_lift_program(env: DexProgramEnv, obs: RoleObs) -> Program:
    """Build the fixed-camera clutter lift with the task's cell and role layouts."""
    cfg = env.cfg
    with engine.build(
        FIXED_CAMERA_CLUTTER_LIFT_PROGRAM,
        profile=env.profile,
        info=Info(cfg.scene.num_envs, cfg.sim.device),
        deploy=deployment_build(cfg),
    ) as graph:
        task = FixedCameraClutterLiftTask(env, obs)
        task.deployment_plan = task.robot_plan()
    return task.program(graph)


@register_program_builder(TACTILE_FIXED_CAMERA_CLUTTER_LIFT_PROGRAM)
def build_tactile_fixed_camera_clutter_lift_program(env: DexProgramEnv, obs: RoleObs) -> Program:
    """Build the fixed-camera clutter lift with touch, with the task's cell and role layouts."""
    cfg = env.cfg
    with engine.build(
        TACTILE_FIXED_CAMERA_CLUTTER_LIFT_PROGRAM,
        profile=env.profile,
        info=Info(cfg.scene.num_envs, cfg.sim.device),
        deploy=deployment_build(cfg),
    ) as graph:
        task = TactileFixedCameraClutterLiftTask(env, obs)
        task.deployment_plan = task.robot_plan()
    return task.program(graph)
