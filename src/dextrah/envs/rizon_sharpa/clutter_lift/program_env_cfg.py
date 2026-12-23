"""Rizon4s-Sharpa lift from clutter on the program engine: the state teacher, and the two
policies that see the scene through a camera and are told which object to pick, one through
a foveated retina whose gaze it moves and one through the camera's whole image, each also as
a task whose policy feels the objects through the hand's TacMap maps.

The robot, timing, simulation, table jitter, curriculum and reward tables are the
Rizon-Sharpa lift's, read from its cfg, with the robot's visual meshes instanced and the
objects spawned upright. The task's own values are the clutter (its objects and their
layout), the goal held above the table and, for a camera policy, the camera, its image's
encoder and, for the foveated one, its retina.
"""

from __future__ import annotations

import copy
import dataclasses
from dataclasses import MISSING
from typing import TYPE_CHECKING, Any

from dextrah.adr.events import COLLECTION_MATERIAL
from dextrah.assets.rizon_sharpa.rizon_sharpa import RIZON4S_SHARPA_INSTANCEABLE_USD
from dextrah.compat.isaaclab_cfg import (
    ArticulationCfg,
    InteractiveSceneCfg,
    SimulationCfg,
    configclass,
)
from dextrah.envs.program_env_cfg import (
    AdrRange,
    FingerCurlGateCfg,
    GoalCfg,
    JointResetCfg,
    KnobRecord,
    PhysicsDRCfg,
    ProgramEnvCfg,
    TableCfg,
    TactileCfg,
    VisualDRCfg,
    physics_dr_initial_ranges,
)
from dextrah.envs.renderer_cfg import DextrahRendererCfg
from dextrah.envs.rizon_sharpa.clutter_lift.obs_layouts import (
    rs_clutter_teacher,
    rs_fixed_camera_clutter_student,
    rs_foveated_clutter_student,
    rs_tactile_fixed_camera_clutter_student,
    rs_tactile_foveated_clutter_student,
)
from dextrah.envs.rizon_sharpa.lift.program_env_cfg import DextrahRizonSharpaLiftProgramEnvCfg
from dextrah.nodes.camera_rig import CameraStreamCfg, NoCameraMaskCfg, RobotBaseCameraParentCfg
from dextrah.nodes.gaze import GAZE_ACTION_DIM

if TYPE_CHECKING:
    from dextrah.program.obs_layout import RoleObs

_RS_LIFT = DextrahRizonSharpaLiftProgramEnvCfg()
_RS_LIFT_PHYSICS_DR = _RS_LIFT.physics_dr()
_LIFT_OBJECT_MASS = _RS_LIFT_PHYSICS_DR["object_scale_mass"]
# Every env's objects come from prototypes shared across envs, so PhysX replicates them too.
_CLUTTER_SCENE = _RS_LIFT.scene.replace(replicate_physics=True)

# The lift's physics randomization, with the object's terms on the clutter's objects. They
# are a collection, which changes two things:
# - Isaac Lab's material randomizer refuses a collection, so that term runs on
#   ``COLLECTION_MATERIAL``.
# - The mass term leaves the inertia as authored. The pinned Isaac Lab's PhysX collection
#   cannot write inertias (``set_inertias_index`` hands PhysX one number per body in place
#   of nine), so a scaled mass keeps its object's inertia on both backends.
RS_CLUTTER_PHYSICS_DR: dict[str, PhysicsDRCfg] = {
    **_RS_LIFT_PHYSICS_DR,
    "object_physics_material": dataclasses.replace(
        _RS_LIFT_PHYSICS_DR["object_physics_material"], func=COLLECTION_MATERIAL
    ),
    "object_scale_mass": dataclasses.replace(
        _LIFT_OBJECT_MASS, params={**_LIFT_OBJECT_MASS.params, "recompute_inertia": False}
    ),
}


def _clutter_curriculum(
    adr_table: dict[str, dict[str, AdrRange]],
) -> dict[str, dict[str, AdrRange]]:
    """The lift's scalar curriculum with the objects spawned upright and the held object
    left unpushed at every level: a tilted spawn rolls an object into its neighbours, and
    the wrench would push only the target."""
    table = copy.deepcopy(adr_table)
    table["object_spawn"]["rotation"] = (0.0, 0.0)
    table["object_wrench"]["max_linear_accel"] = (0.0, 0.0)
    return table


@configclass
class ClutterCfg(KnobRecord):
    """The objects each env holds, drawn from ``dextrah.assets.object_nouns``, and their layout
    on the table (``ClutterObjectSourceNodeCfg``)."""

    num_objects: int = MISSING
    color: tuple[float, float, float] = MISSING  # every object's diffuse (r, g, b)
    # Object centres lie where each env's own table, table_edge_margin [m] inside its edge,
    # meets the rectangle the hand's grasp centre reaches, metres in the env frame.
    reach_x: tuple[float, float] = MISSING
    reach_y: tuple[float, float] = MISSING
    table_edge_margin: float = MISSING
    min_separation: float = MISSING  # metres, the least distance between two object centres
    density: float = MISSING  # kg/m^3


@configclass
class TableGoalCfg(GoalCfg):
    """A goal held over the middle of the clutter region at a height above the live table top."""

    height_above_table: float = MISSING


@configclass
class DextrahRizonSharpaClutterLiftProgramEnvCfg(ProgramEnvCfg):
    """Pick the target object out of five and hold it 0.25 m above the table: the state
    teacher, which reads every object's state, target first."""

    sim_dt = _RS_LIFT.sim_dt
    decimation = _RS_LIFT.decimation
    episode_length_s = _RS_LIFT.episode_length_s
    physics_reset_dwell = _RS_LIFT.physics_reset_dwell
    # No camera stream: the teacher renders none, and the foveated policy's one camera is
    # its own record (``foveated_camera``). The fixed-camera policy's is a stream.
    cameras = {}
    sim: SimulationCfg = _RS_LIFT.sim
    scene: InteractiveSceneCfg = _CLUTTER_SCENE.replace(num_envs=3072)
    renderer_cfg: DextrahRendererCfg = DextrahRendererCfg()
    # True gives each env its own dome light, re-drawn at that env's reset, where False has
    # the one every env shares, re-drawn at any env's reset. It needs renderer=ovrtx, which
    # keeps a dome light to its env, or Newton's Warp renderer, which shows each env's own
    # behind its scene and holds each HDR texture once. Under OVRTX each dome light holds its
    # own copy of its HDR texture, about 37 MiB of GPU memory per env with the pinned 4k
    # textures, so a GPU fits fewer envs than with the shared light unless the foveated task
    # draws them smaller (its ``dome_light_texture_width_px``).
    dome_light_per_env: bool = False

    profile_cfg = _RS_LIFT.profile_cfg
    # The lift's robot with its visual meshes instanced: with a private copy per env, the
    # host holds on the order of 100 GB of them at 4096 envs a GPU.
    robot_cfg: ArticulationCfg = _RS_LIFT.robot_cfg.replace(
        spawn=_RS_LIFT.robot_cfg.spawn.replace(usd_path=RIZON4S_SHARPA_INSTANCEABLE_USD)
    )
    joint_reset: JointResetCfg = _RS_LIFT.joint_reset
    finger_curl_gate: FingerCurlGateCfg = _RS_LIFT.finger_curl_gate
    table: TableCfg = _RS_LIFT.table

    # The reach rectangle is the largest one whose every point the open hand's grasp centre
    # gets to, at the height of an object on the table, for some palm pose the fabric allows.
    # Its near side in x is where the arm folds against its base, which most tables' edges
    # stop short of; its far side is the fabric's standoff from its front wall. In y the
    # fabric's left wall stops the hand, and the rectangle reaches as far right of the base
    # as that lets it reach left, which the hand gets to with its palm turned toward the
    # right.
    clutter: ClutterCfg = ClutterCfg(
        num_objects=5,
        color=(0.05, 0.15, 0.80),
        reach_x=(0.24, 0.80),
        reach_y=(-0.46, 0.46),
        table_edge_margin=0.05,
        min_separation=0.25,
        density=500.0,
    )
    goal: TableGoalCfg = TableGoalCfg(tolerance=_RS_LIFT.goal.tolerance, height_above_table=0.25)

    num_adr_increments: int = _RS_LIFT.num_adr_increments
    # The curriculum advances once more than this share of all envs has been in the success
    # region for this many consecutive env steps: every episode then ends and the next level
    # starts.
    success_for_adr: float = _RS_LIFT.success_for_adr
    min_steps_for_dr_change: int = 5
    physics_adr_initial_ranges = physics_dr_initial_ranges(RS_CLUTTER_PHYSICS_DR)
    physics_adr_ranges = copy.deepcopy(_RS_LIFT.physics_adr_ranges)
    adr_custom_cfg_dict = _clutter_curriculum(_RS_LIFT.adr_custom_cfg_dict)
    static_params_dict = copy.deepcopy(_RS_LIFT.static_params_dict)

    def derive_task_cfg(self) -> None:
        """Refuse the orientation mode the clutter state channel does not implement."""
        super().derive_task_cfg()
        # ``ClutterStateNode`` perturbs every object's orientation additively, and no clutter
        # channel reads the mode's one-object rotation: "so3" would only rename the graph.
        if self.object_rot_noise_mode != "additive":
            raise ValueError(
                f"{type(self).__name__}.object_rot_noise_mode={self.object_rot_noise_mode!r} "
                "must be 'additive': "
                "the clutter lifts do not implement the SO(3) orientation window"
            )

    def spawns_objects_per_env(self) -> bool:
        return False

    def physics_dr(self) -> dict[str, PhysicsDRCfg]:
        return RS_CLUTTER_PHYSICS_DR

    def obs_layouts(self) -> RoleObs:
        return rs_clutter_teacher(self.clutter.num_objects)

    PROGRAM: str = "clutter_lift"

    def program_inputs(self) -> dict[str, Any]:
        return {"obs": self.obs_layouts()}


@configclass
class FoveatedCameraCfg(KnobRecord):
    """The foveated camera: one of the cell's cameras, whose lens and mount the builder reads
    from the cell, and the retina it samples through. The retina's keys are the sensor's own
    (``isaaclab_fovi``'s ``FoveatedCameraCfg``): training's camera
    (``FoveatedCameraSourceNodeCfg``) traces that retina, and a deployed policy samples it out
    of the camera's lens frame (``RetinaSamplerNodeCfg``)."""

    camera: str = MISSING  # the cell camera key
    clipping_range: tuple[float, float] = MISSING  # near and far [m]
    # Each reset remounts the camera within this far of its pose along each axis [m] and
    # this much about each axis [deg].
    rand_pos_range_m: float = MISSING
    rand_rot_range_deg: float = MISSING
    cmf_a_deg: float = MISSING  # the magnification constant [deg]; smaller foveates harder
    foveated_res: int = MISSING  # the foveated image's side [samples]
    # Pooling reads a retina ``pool_res_mult`` times as dense per side and averages each block
    # onto one sample of the foveated image, which smooths what one ray, or one pixel, per
    # sample aliases. A run turns it on for training's traced camera (``pool_enabled``) and
    # for the deployed sampler (``pool_enabled_deploy``) apart: a renderer may anti-alias the
    # traced image its own way, and a camera's frame of pixels has the pooling alone.
    pool_enabled: bool = MISSING
    pool_enabled_deploy: bool = MISSING
    pool_res_mult: int = MISSING
    # The age of the foveated image when the policy reads it, as every camera stream states
    # it (``CameraStreamCfg``): whole control steps and a fraction of one, each a (lo, hi)
    # range. The task takes zero only (``FoveatedClutterLiftTask``).
    delay_steps: tuple[int, int] = MISSING
    delay_fraction: tuple[float, float] = MISSING


@configclass
class GazeCfg(KnobRecord):
    """How the policy's gaze action turns the foveated camera's retina
    (``SoftwareGazeNodeCfg``), its keys those of ``isaaclab_fovi``'s gaze action."""

    # The gaze's change per step at an action of 1 and its largest distance from the
    # camera's optical axis, both in field radii (half the retina's field of view).
    step_size: float = MISSING
    gaze_limit: float = MISSING


@configclass
class FrozenVisionEncoderCfg(KnobRecord):
    """The frozen vision encoder whose tokens of the camera's image the policy observes. It
    runs beside the env, once per look, and the agent trains on its tokens. The foveated task
    reads the foveated image with it (``FoveatedEncoderNodeCfg``), the fixed-camera task the
    camera's whole image (``ImageEncoderNodeCfg``)."""

    # A model repo on Hugging Face at the commit that fixes its bytes
    # (hf://<org>/<repo>@<40-hex commit>): fovi's for the foveated image, a transformers
    # DINOv3 for a whole image. The foveated image's may instead be the absolute path of a
    # fovi training run's folder.
    weights: str = MISSING
    patch_size: int = MISSING  # a patch's side [samples or pixels]
    embed_dim: int = MISSING  # the tokens' width
    # Run the encoder through torch.compile: its first call compiles it for the env count.
    compile: bool = MISSING


@configclass
class DextrahRizonSharpaInstructedClutterLiftProgramEnvCfg(
    DextrahRizonSharpaClutterLiftProgramEnvCfg
):
    """What the clutter lifts seen through a camera share: a policy that reads a frozen
    encoder's tokens of its camera's image and is told which object to pick. Each task states
    its camera and its encoder."""

    scene: InteractiveSceneCfg = _CLUTTER_SCENE.replace(num_envs=1248)
    # The camera's image is rendered and encoded only for the states a policy decides in, which
    # is every state unless the policy decides several controls at a time.
    policy_observations_at_decision_steps: bool = True
    visual_dr: VisualDRCfg = _RS_LIFT.visual_dr
    # The width [pixels] the dome light's HDR textures are resampled down to, each derived
    # once into this machine's cache; None draws them as pinned (4096 wide). A dome light's
    # memory follows its texture's pixel count, so a smaller width fits more envs with
    # ``dome_light_per_env``.
    dome_light_texture_width_px: int | None = None
    frozen_vision_encoder: FrozenVisionEncoderCfg = MISSING

    def __post_init__(self) -> None:
        super().__post_init__()
        self._render_once_per_policy_step()

    def derive_task_cfg(self) -> None:
        super().derive_task_cfg()
        # Again here: an override may have changed the decimation after construction.
        self._render_once_per_policy_step()

    def _render_once_per_policy_step(self) -> None:
        self.sim.render_interval = self.decimation


@configclass
class DextrahRizonSharpaFoveatedClutterLiftProgramEnvCfg(
    DextrahRizonSharpaInstructedClutterLiftProgramEnvCfg
):
    """The clutter lift seen through a foveated retina on the centre Basler fisheye, whose
    gaze the policy moves, the object to pick named by an instruction."""

    foveated_camera: FoveatedCameraCfg = FoveatedCameraCfg(
        camera="basler_center",
        # The far plane is past the lighting dome, so the background renders.
        clipping_range=(0.01, 60.0),
        # The spread a policy must tolerate between the cell's calibration and a remounted
        # camera.
        rand_pos_range_m=0.03,
        rand_rot_range_deg=2.0,
        cmf_a_deg=3.483134,
        foveated_res=128,
        # Training traces one ray per sample; a deployed policy pools 2 x 2 pixels a sample.
        pool_enabled=False,
        pool_enabled_deploy=True,
        pool_res_mult=2,
        delay_steps=(0, 0),
        delay_fraction=(0.0, 0.0),
    )
    # The retina spans the lens's short side (96.7 deg): a field radius of 48.35 deg. A gaze
    # limit of 1.5 field radii reaches the table's sides, which lie along the lens's long
    # side. The policy moves the gaze once per look, and a full step crosses one field
    # radius: anything the foveated image shows can be fixated by the next look.
    gaze: GazeCfg = GazeCfg(step_size=1.0, gaze_limit=1.5)
    # A DINOv3 ViT-S+ fine-tuned on ImageNet through 128-sample foveated images of every
    # magnification, so one checkpoint reads the foveated image at any cmf_a_deg.
    frozen_vision_encoder: FrozenVisionEncoderCfg = FrozenVisionEncoderCfg(
        weights=(
            "hf://fovi-pytorch/fovi-dinov3-splus_omni-warped-cartesian_res-128_in1k"
            "@086795d40fe1c1ef8ecb973946f057183d537ec8"
        ),
        patch_size=16,
        embed_dim=384,
        # At 4096 envs the encoder takes 0.49 s of a looked-at step on an RTX 6000 Ada, more
        # than the physics of the four controls it is looked at for, and 0.31 s compiled.
        compile=True,
    )

    def non_robot_action_dim(self) -> int:
        return GAZE_ACTION_DIM

    def obs_layouts(self) -> RoleObs:
        return rs_foveated_clutter_student(self.clutter.num_objects)

    PROGRAM: str = "foveated_clutter_lift"


@configclass
class DextrahRizonSharpaFixedCameraClutterLiftProgramEnvCfg(
    DextrahRizonSharpaInstructedClutterLiftProgramEnvCfg
):
    """The clutter lift seen whole through the centre Basler fisheye at 480 x 300, the object
    to pick named by an instruction: the foveated task without a retina or a gaze."""

    # The env count a 48 GiB GPU holds of the 480 x 300 image under PhysX with Isaac RTX,
    # which takes about 150 MiB of GPU memory per env.
    scene: InteractiveSceneCfg = _CLUTTER_SCENE.replace(num_envs=208)
    # The lens's whole image at a quarter of its calibrated 1920 x 1200, remounted at each
    # reset by the spread the foveated task's camera has. The far plane is past the lighting
    # dome, so the background renders. The stream is named "left", the port a deployment
    # carries the camera before the robot on.
    cameras = {
        "left": CameraStreamCfg(
            camera="basler_center",
            fabric_obstacle=False,
            parent=RobotBaseCameraParentCfg(),
            pair_with=None,
            img_width=480,
            img_height=300,
            data_types=("rgb",),
            flip="none",
            depth_clip_far=60.0,
            mask=NoCameraMaskCfg(),
            rand_rot_range_deg=2.0,
            rand_pos_range_m=0.03,
            mount_jitter="parent_euler",
            delay_steps=(0, 0),
            delay_fraction=(0.0, 0.0),
            pair_skew_fraction=(0.0, 0.0),
        )
    }
    # The standard DINOv3 ViT-S+, as its authors released it: the image's 300 rows are padded
    # to 19 patches, which with its 30 columns makes 570 tokens.
    frozen_vision_encoder: FrozenVisionEncoderCfg = FrozenVisionEncoderCfg(
        weights=(
            "hf://facebook/dinov3-vits16plus-pretrain-lvd1689m"
            "@c93d816fc9e567563bc068f01475bec89cc634a6"
        ),
        patch_size=16,
        embed_dim=384,
        compile=True,
    )

    def obs_layouts(self) -> RoleObs:
        return rs_fixed_camera_clutter_student(self.clutter.num_objects)

    PROGRAM: str = "fixed_camera_clutter_lift"


# What a camera policy with touch feels: the hand's TacMap maps of every object of its env
# (``ClutterTactileSourceNodeCfg``), which tell a grasp of the instructed object from a brush
# against another. A stride of 4 over the sensor's 240 x 240 taxels gives 60 x 60 maps, which
# the policy reads as the sensor gives them, without a delay.
_CLUTTER_TOUCH = TactileCfg(
    resolution_step=4,
    delay_steps=(0, 0),
    delay_fraction=(0.0, 0.0),
    finger_delay_fraction=(0.0, 0.0),
)


@configclass
class DextrahRizonSharpaTactileFoveatedClutterLiftProgramEnvCfg(
    DextrahRizonSharpaFoveatedClutterLiftProgramEnvCfg
):
    """The foveated clutter lift with touch. PhysX only: the TacMap sensor is a PhysX ray
    caster."""

    tactile: TactileCfg = _CLUTTER_TOUCH

    def obs_layouts(self) -> RoleObs:
        return rs_tactile_foveated_clutter_student(self.clutter.num_objects)

    PROGRAM: str = "tactile_foveated_clutter_lift"


@configclass
class DextrahRizonSharpaTactileFixedCameraClutterLiftProgramEnvCfg(
    DextrahRizonSharpaFixedCameraClutterLiftProgramEnvCfg
):
    """The fixed-camera clutter lift with touch. PhysX only: the TacMap sensor is a PhysX ray
    caster."""

    tactile: TactileCfg = _CLUTTER_TOUCH

    def obs_layouts(self) -> RoleObs:
        return rs_tactile_fixed_camera_clutter_student(self.clutter.num_objects)

    PROGRAM: str = "tactile_fixed_camera_clutter_lift"
