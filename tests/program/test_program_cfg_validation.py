"""Program node cfgs check their own fields when they are built.

A check that reads only a cfg's own fields runs in that cfg's ``__post_init__``
after ``NodeCfg`` validates field types, so a bad value fails where the cfg is written, before
any node is made or any scene object spawned; checks that read wiring, the env, the
profile or the simulator stay at ``make()`` or later. One row per moved check: the
cfg is built from its smallest valid field set (``VALID``) with one change and must
raise that check's message. Row ids name ``<Cfg>.<check>``.

A task cfg's observation annealing range and its observation table are checked for every
registered task by ``validate_program_cfg``.
"""

import ast
import importlib
import inspect
import math
import pathlib
import pkgutil
import textwrap
from dataclasses import MISSING, dataclass, replace
from dataclasses import fields as dataclass_fields
from types import SimpleNamespace

import gymnasium as gym
import pytest
from dex_tensors.engine import NodeCfg

import dextrah.nodes
import dextrah.program
import dextrah.tasks
from dextrah.compat.isaaclab_cfg import ArticulationCfg, RendererCfg, resolve_presets
from dextrah.envs import list_tasks
from dextrah.envs.program_env_cfg import ProgramEnvCfg, validate_program_cfg
from dextrah.nodes import clutter as clutter
from dextrah.nodes import clutter_tactile as clutter_tactile
from dextrah.nodes import delay as delay
from dextrah.nodes import fabric as fabric
from dextrah.nodes import fixture as fixture
from dextrah.nodes import frozen_vision_encoder as frozen_vision_encoder
from dextrah.nodes import gaze as gaze
from dextrah.nodes import goal as goal
from dextrah.nodes import gripper as gripper
from dextrah.nodes import keypoint as keypoint
from dextrah.nodes import kinematics as kinematics
from dextrah.nodes import language as language
from dextrah.nodes import mesh_distance as mesh
from dextrah.nodes import reposing as reposing
from dextrah.nodes import tactile as tactile
from dextrah.nodes.contact import (
    ContactBinaryNodeCfg,
    ContactForcePenaltyNodeCfg,
    ContactForcesObsNodeCfg,
    ContactPenaltyNodeCfg,
    ContactSensorSourceNodeCfg,
    FingertipPosContactFlatNodeCfg,
    HandAuxNodeCfg,
)
from dextrah.nodes.retina_sampler import RetinaSamplerNodeCfg
from dextrah.nodes.scene.adr_stepper import ADRStepperNodeCfg
from dextrah.nodes.scene.articulation import ArticulationSourceNodeCfg
from dextrah.nodes.scene.camera import CameraSourceNodeCfg
from dextrah.nodes.scene.clutter_objects import ClutterObjectSourceNodeCfg
from dextrah.nodes.scene.contact_sensor import (
    ContactSensorSourceNodeCfg as SceneContactSensorSourceNodeCfg,
)
from dextrah.nodes.scene.foveated_camera import FoveatedCameraSourceNodeCfg
from dextrah.nodes.scene.mesh_object import MeshObjectSourceNodeCfg, MeshSpawnFrame
from dextrah.nodes.scene.primitive_object import PrimitiveObjectSourceNodeCfg
from dextrah.nodes.scene.table import TableSourceNodeCfg
from dextrah.nodes.scene.visual_randomization import VisualRandomizationNodeCfg
from dextrah.nodes.scene.world import GroundPlaneNodeCfg, LightingNodeCfg
from dextrah.program.mesh_colliders import AuthoredMeshHull, CommittedConvexParts
from dextrah.program.obs_layout import OBSERVATION_ANNEALING
from dextrah.robots.cell import FkPointOffsetCfg
from dextrah.sensors.camera import PinholeLens
from dextrah.tasks.nodes import actions as task_actions
from dextrah.tasks.nodes import adr as param_adr
from dextrah.tasks.nodes import episode as task_episode
from dextrah.tasks.nodes import params as param_params
from dextrah.tasks.nodes import randomization as task_randomization
from dextrah.tasks.nodes import rewards as task_rewards
from dextrah.tasks.nodes import success as task_success
from dextrah.tasks.observations import geometry as obs_geometry
from dextrah.tasks.observations import images as obs_images
from dextrah.tasks.observations import robot_state as obs_robot_state

ConfigValue = (
    str
    | int
    | float
    | bool
    | None
    | MeshSpawnFrame
    | SimpleNamespace
    | ArticulationCfg
    | RendererCfg
    | tuple["ConfigValue", ...]
    | list["ConfigValue"]
    | dict[str, "ConfigValue"]
)


def test_a_task_must_declare_its_cameras_even_when_it_has_none() -> None:
    with pytest.raises(ValueError, match="cameras"):
        validate_program_cfg(ProgramEnvCfg())


# The program env's three packages: the framework, the cold node library and the hot task layer.
PROGRAM_PACKAGES = (dextrah.program, dextrah.nodes, dextrah.tasks)


def _program_cfg_classes() -> list[type]:
    """Every ``NodeCfg`` subclass defined in the program packages."""
    for package in PROGRAM_PACKAGES:
        for info in pkgutil.walk_packages(package.__path__, package.__name__ + "."):
            importlib.import_module(info.name)
    seen: set[type] = set()
    todo = list(NodeCfg.__subclasses__())
    while todo:
        cls = todo.pop()
        if cls not in seen:
            seen.add(cls)
            todo.extend(cls.__subclasses__())
    prefixes = tuple(package.__name__ + "." for package in PROGRAM_PACKAGES)
    return sorted(
        (cls for cls in seen if cls.__module__.startswith(prefixes)),
        key=lambda cls: f"{cls.__module__}.{cls.__qualname__}",
    )


def _cfg_id(cls: type) -> str:
    return f"{cls.__module__.rsplit('.', 1)[-1]}.{cls.__qualname__}"


ENV_PATH = "/World/envs/env_.*/"
TARGET_PATH = ENV_PATH + "board/board"
RECEPTACLE = dict(
    compute_receptacle_unwanted_contact=True,
    target_object_contact_path=TARGET_PATH,
    receptacle_contact_filter_paths=(ENV_PATH + "Robot/.*", ENV_PATH + "object"),
    expected_receptacle_filter_count=2,
)
LIFT_CENTRE = dict(x_center=-0.6, y_center=0.1, left_right_offset=0.0, height_above_table=0.4)
NO_LIFT_CENTRE = dict.fromkeys(LIFT_CENTRE)
PEG_PHYSICS = dict(
    object_contact_offset=0.001,
    linear_damping=0.1,
    angular_damping=0.1,
    solver_position_iterations=32,
    solver_velocity_iterations=1,
    stabilization_threshold=0.001,
    max_depenetration_velocity=5.0,
    max_linear_velocity=100.0,
    max_angular_velocity=100.0,
)
UNIT_QUAT = (0.0, 0.0, 0.0, 1.0)
FISHEYE = dict(
    model="fisheye",
    image_size=(1200, 1920),
    intrinsics=(712.0, 712.0, 960.0, 600.0),
    distortion=(0.0, 0.0, 0.0, 0.0),
    max_angle_deg=95.0,
)
ROBOT_ASSET = ArticulationCfg(prim_path="/World/envs/env_.*/Robot")


def spawn_frame(*, follow: bool = False, mated: bool = False) -> MeshSpawnFrame:
    return MeshSpawnFrame(
        spawn_pos=(-0.55, -0.1, 0.35),
        base_quat=UNIT_QUAT,
        follow_table_translation=follow,
        mated_anchor=mated,
    )


FRAME = dict(NO_LIFT_CENTRE, spawn_frame=spawn_frame(), **PEG_PHYSICS)
K = ((100.0, 0.0, 79.5), (0.0, 100.0, 59.5), (0.0, 0.0, 1.0))
MEASURED_K = dict(intrinsic_matrix=K, intrinsics_source_resolution=(160, 120))
# The env cfg's curriculum the ADR stepper carries (adr_boundary).
ADR_BOUNDARY = dict(
    adr_cfg_dict={"num_increments": 50},
    adr_custom_cfg_dict={},
    starting_adr_increments=0,
    enable_adr=True,
    enable_adr_advancement=True,
    num_adr_increments=50,
    success_for_adr=0.5,
    min_steps_for_dr_change=0,
)

# The smallest field set each validated cfg accepts; a row changes one field.
VALID: dict[type, dict[str, ConfigValue]] = {
    ContactSensorSourceNodeCfg: dict(
        finger_bodies={"index": "index_link_3"},
        robot_prim_name="Robot",
        manipulated_object_contact_path=ENV_PATH + "object",
        contact_force_threshold=0.1,
        expected_manipulated_object_filter_count=1,
    ),
    ContactForcesObsNodeCfg: dict(finger_order=("index",)),
    ContactPenaltyNodeCfg: dict(scale=0.1, rich_region_size=0.5, reduction_scalar=0.1),
    ContactForcePenaltyNodeCfg: dict(
        force_input_kind="vector",
        aggregation="max",
        force_threshold=0.0,
        final_scale=0.1,
        adr_start=20.0,
        adr_end=50.0,
    ),
    ContactBinaryNodeCfg: dict(threshold=0.1),
    FingertipPosContactFlatNodeCfg: dict(num_fingertips=4, contact_indices=(0, 1, 3, 4)),
    HandAuxNodeCfg: dict(num_fingertips=4),
    ArticulationSourceNodeCfg: dict(reset_robots_on_first_only=False, robot_cfg=ROBOT_ASSET),
    PrimitiveObjectSourceNodeCfg: dict(LIFT_CENTRE),
    MeshObjectSourceNodeCfg: dict(
        usd_subprim_path="",
        spawn_objects_per_env=False,
        newton_collider=AuthoredMeshHull(),
        **LIFT_CENTRE,
    ),
    CameraSourceNodeCfg: dict(
        name="left",
        parent_link=None,
        pos=(0.0, 0.0, 0.5),
        quat_xyzw=UNIT_QUAT,
        data_types=("rgb",),
        img_width=160,
        img_height=120,
        focal_length_mm=1.9,
        horizontal_aperture_mm=3.9,
        intrinsic_matrix=None,
        intrinsics_source_resolution=None,
        depth_clip_far=2.0,
        lens=PinholeLens(),
        mask_depth_threshold=None,
        flip="none",
        rand_rot_range_deg=0.0,
        rand_pos_range_m=0.0,
        mount_jitter="parent_euler",
        renderer_cfg=None,
    ),
    FoveatedCameraSourceNodeCfg: dict(
        name="center",
        pos=(0.0, 0.0, 0.5),
        quat_xyzw=UNIT_QUAT,
        camera_model=FISHEYE,
        cmf_a_deg=3.0,
        foveated_res=128,
        pool_enabled=False,
        pool_res_mult=2,
        clipping_range=(0.01, 60.0),
        rand_pos_range_m=0.0,
        rand_rot_range_deg=0.0,
        renderer_cfg=RendererCfg(),
    ),
    RetinaSamplerNodeCfg: dict(
        camera_model=FISHEYE,
        cmf_a_deg=3.0,
        foveated_res=128,
        pool_enabled=False,
        pool_res_mult=2,
    ),
    ClutterObjectSourceNodeCfg: dict(
        entity_name="object",
        num_objects=5,
        seed=0,
        color=(0.05, 0.15, 0.80),
        reach_x=(0.2, 0.8),
        reach_y=(-0.4, 0.4),
        table_edge_margin=0.05,
        table_half_extents=(0.5, 0.6, 0.02),
        min_separation=0.25,
        density=500.0,
    ),
    TableSourceNodeCfg: dict(
        world_yaml_name="kuka_allegro_boxes",
        table_usd="table.usd",
        max_trans=0.0,
        max_z_rotation=0.0,
    ),
    VisualRandomizationNodeCfg: dict(
        table_shader_subpath="table/Looks/OmniPBR/Shader",
        num_adr_increments=50,
        dome_light_per_env=False,
        dome_light_texture_width_px=256,
    ),
    GroundPlaneNodeCfg: dict(visible=True),
    LightingNodeCfg: dict(dome_per_env=False),
    SceneContactSensorSourceNodeCfg: dict(finger_bodies={"index": "index_link_3"}),
    ADRStepperNodeCfg: dict(ADR_BOUNDARY),
    fabric.FabricNodeCfg: dict(
        robot_config="robot",
        world_name="world",
        dt=1 / 60.0,
        decimation=2,
        time_dilation=2.0,
        integration_period=1 / 60.0,
        max_step_dt=1 / 60.0,
        camera_collisions=None,
        eager=False,
    ),
    fabric.FabricTargetsNodeCfg: dict(time_dilation=2.0),
    fixture.FixtureSourceNodeCfg: dict(
        entity_name="board",
        board_prim_name="board",
        usd_path="absent.usd",
        usd_subprim_path="",
        board_pos=(0.0, 0.0, 0.0),
        board_rot=(0.0, 0.0, 0.0, 1.0),
        board_scale_min=1.0,
        board_scale_max=1.0,
        collision_enabled=True,
        contact_offset=0.001,
        follow_table_translation=False,
        seat_pos_local=(0.0, 0.0, 0.0),
        seat_quat_local=(0.0, 0.0, 0.0, 1.0),
        insertion_axis_local=(0.0, 0.0, 1.0),
    ),
    fixture.SceneSpawnOffsetsNodeCfg: dict(
        peg_nominal_xy=(0.0, 0.0),
        board_nominal_xy=(1.0, 1.0),
        peg_footprint_xy_size=(0.1, 0.1),
        board_footprint_xy_size=(0.2, 0.2),
        rejection_sampling_max_tries=0,
        rejection_sampling_padding=0.0,
    ),
    goal.InsertionGoalNodeCfg: dict(
        final_goal_offset=(0.0, 0.0, 0.0),
        goal_quat=(0.0, 0.0, 0.0, 1.0),
        above_height=0.1,
        initial_goal_height=0.2,
        midpoint_increment=10,
        max_increment=20,
        num_adr_increments=50,
        tolerance_initial=0.1,
        tolerance_final=0.01,
        anneal_goal_path=True,
    ),
    goal.HeldPathFractionNodeCfg: dict(path_step=0, num_adr_increments=50),
    gripper.HomeCenteredActionTargetsNodeCfg: dict(arm_idx=0),
    gripper.GatedExpRewardNodeCfg: dict(gate_sharpness=12.0),
    gripper.GraspRewardNodeCfg: dict(
        near_weight=2.0,
        contact_weight=2.0,
        gate_sharpness=12.0,
        close_ref=0.8,
        finger_fk_indices=(1, 2),
        contact_force_ref=0.2,
        closure_cap=0.95,
        lifted_gate_sharpness=15.0,
        lifted_gate_floor=0.0,
    ),
    gripper.ObjectSupportHeightNodeCfg: dict(world_yaml_name="droid_fr3_boxes"),
    gripper.ActionRatePenaltyNodeCfg: dict(weight=0.1),
    gripper.DeadbandContactPenaltyNodeCfg: dict(force_deadband_n=5.0),
    gripper.FingerContactSourceNodeCfg: dict(
        finger_bodies={"left": "left_finger", "right": "right_finger"}, robot_prim_name="Robot"
    ),
    keypoint.KeypointNodeCfg: dict(half_extents=(0.1, 0.1, 0.1)),
    keypoint.KeypointFlatNodeCfg: {},
    keypoint.GraspFrameNodeCfg: dict(base_rotation=(0.0, 0.0, 0.0, 1.0), z_offset=0.0),
    kinematics.PalmPoseNodeCfg: dict(palm_index=0),
    kinematics.FKBodyPoseNodeCfg: dict(link_names=("palm",)),
    kinematics.FKRuntimeNodeCfg: dict(point_offsets=()),
    kinematics.PalmPoseFromFKNodeCfg: dict(palm_index=0, control_frame="palm"),
    kinematics.ConstantsNodeCfg: dict(produce_object_goal=True, object_goal=(0.0, 0.0, 0.0)),
    mesh.MeshDistanceSourceNodeCfg: dict(prim_regexes=("/World/envs/env_.*/object",)),
    reposing.ResamplingGoalNodeCfg: dict(
        x_range=(0.0, 1.0),
        y_range=(0.0, 1.0),
        z_range=(0.0, 1.0),
        roll_range=(0.0, 0.0),
        pitch_range=(0.0, 0.0),
        yaw_range=(0.0, 0.0),
        resample_threshold=0.0,
    ),
    reposing.ContactGatedReposingRewardNodeCfg: dict(
        contact_gate_threshold=1.0, good_contact_weight=0.1
    ),
    reposing.RelativeArmAbsoluteHandActionMappingNodeCfg: dict(max_delta=0.1, num_arm_joints=7),
    tactile.SharpaTactileSourceNodeCfg: dict(
        finger_bodies={"index": "index_link"},
        finger_order=("index",),
        blur=False,
        max_distance=0.015,
        cpd_max_dist=0.5,
        correction_scale=1e-3,
        pts_offsets=0.0,
        offset_pos=(0.0, 0.0, 0.0),
        offset_rot_xyzw=(0.0, 0.0, 0.0, 1.0),
        pattern_resolution=0.01,
        pattern_size=(0.5, 0.5),
        robot_prim_name="Robot",
        resolution_step=4,
        target_mesh_prim_expr="/World/envs/env_.*/object",
        contact_threshold_uint8=1.0,
    ),
    tactile.TactileAnchorNodeCfg: dict(finger_order=("index",)),
    tactile.TactilePreprocNodeCfg: dict(blur=True, resolution_step=4),
    gaze.GazeActionSplitNodeCfg: dict(robot_action_dim=29),
    gaze.SoftwareGazeNodeCfg: dict(
        step_size=0.1, gaze_limit=1.0, step_dt=1 / 60.0, field_radius_deg=48.0
    ),
    gaze.GazeTeacherNodeCfg: dict(
        camera_model=FISHEYE, field_radius_deg=48.0, step_size=0.1, gaze_limit=1.0
    ),
    frozen_vision_encoder.FoveatedEncoderNodeCfg: dict(
        weights="hf://org/repo@0123456789abcdef0123456789abcdef01234567",
        retina_fov_deg=96.0,
        cmf_a_deg=3.0,
        foveated_res=128,
        patch_size=16,
        embed_dim=384,
        compile=False,
    ),
    frozen_vision_encoder.ImageEncoderNodeCfg: dict(
        weights="hf://org/repo@0123456789abcdef0123456789abcdef01234567",
        img_height=300,
        img_width=480,
        patch_size=16,
        embed_dim=384,
        compile=False,
    ),
    clutter.TableRelativeGoalNodeCfg: dict(
        x_center=0.5,
        y_center=0.0,
        table_x_center=0.5,
        table_y_center=0.0,
        height_above_table=0.25,
        robot_height=0.0,
    ),
    clutter.ClutterStateNodeCfg: dict(robot_height=0.0),
    clutter.TargetMeshDistanceNodeCfg: dict(max_depth=0.5, robot_height=0.0),
    language.LanguageInstructionNodeCfg: {},
    task_randomization.NoiseNodeCfg: dict(mode="additive"),
    task_success.ObjectStateNodeCfg: dict(robot_height=0.0),
    task_episode.TimeInSuccessNodeCfg: dict(dt=0.01),
    task_episode.SuccessStreakNodeCfg: dict(
        threshold=0.4, steps=5, num_adr_increments=50, advancement=True
    ),
    task_success.OutOfBoundsNodeCfg: dict(z_min=0.0, x_min=-1.0, x_max=1.0, y_min=-1.0, y_max=1.0),
    task_success.TerminationAggregatorNodeCfg: dict(truncate_on_success=False),
    task_rewards.QuadPenaltyNodeCfg: dict(hand_slice=(0, 2), target_q=(0.0, 0.0)),
    task_rewards.TrueObjectiveNodeCfg: dict(max_adr_level=50.0),
    task_actions.RelativeActionTargetsNodeCfg: dict(num_arm_joints=7),
    obs_robot_state.NominalDeltaNodeCfg: dict(arm_joint_slice=(0, 7)),
    obs_robot_state.JointSliceNodeCfg: dict(joint_slice=(0, 7)),
    obs_geometry.Hand2ObjectObsNodeCfg: dict(num_points_per_arm=5),
    obs_images.ImagePreprocNodeCfg: dict(flip="none", frame_height=100),
    delay.ObservationDelayNodeCfg: dict(
        channels=("img_left_raw",),
        delay_steps=(0, 1),
        delay_fraction=(0.0, 0.0),
        lane_fractions=((0.0, 0.0),),
        capacity=1,
    ),
    delay.CameraDelayNodeCfg: dict(
        channels=("img_left_raw",),
        channel_lanes=(0,),
        delay_steps=(0, 1),
        delay_fraction=(0.0, 0.0),
        lane_fractions=((0.0, 0.0),),
        capacity=1,
    ),
    delay.TactileDelayNodeCfg: dict(
        channels=("sharpa_tactile_deform_raw",),
        delay_steps=(0, 1),
        delay_fraction=(0.0, 0.0),
        lane_fractions=((0.0, 0.0),),
        capacity=1,
    ),
    delay.DelaySelectNodeCfg: dict(channels=("img_left_raw",)),
    obs_geometry.MeshPointDistanceNodeCfg: dict(max_depth=2.0),
    param_params.StaticParameterNodeCfg: dict(static_params_dict={"reward": {"weight": 1.0}}),
    param_adr.ADRValueProviderNodeCfg: dict(
        adr_custom_cfg_dict={"reward": {"weight": (0.0, 1.0)}}, num_adr_increments=50
    ),
    param_adr.ADRFractionNodeCfg: dict(num_adr_increments=50),
    param_params.WrenchNodeCfg: dict(dist_threshold=0.1, trigger_every=10),
}
VALID[clutter_tactile.ClutterTactileSourceNodeCfg] = VALID[tactile.SharpaTactileSourceNodeCfg]

# (id, cfg class, field changes, exception type, message pattern)
ROWS: list[tuple[str, type, dict[str, ConfigValue], type[Exception], str]] = [
    # nodes/contact.py
    (
        "ContactSensorSourceNodeCfg.finger_bodies_empty",
        ContactSensorSourceNodeCfg,
        {"finger_bodies": {}},
        ValueError,
        "finger_bodies is empty",
    ),
    (
        "ContactSensorSourceNodeCfg.finger_body_unnamed",
        ContactSensorSourceNodeCfg,
        {"finger_bodies": {"index": ""}},
        ValueError,
        "finger 'index' has body ''",
    ),
    (
        "ContactSensorSourceNodeCfg.finger_unnamed",
        ContactSensorSourceNodeCfg,
        {"finger_bodies": {"index": "index_link_3", "": "palm_link"}},
        ValueError,
        "finger '' has body",
    ),
    *[
        (
            f"ContactSensorSourceNodeCfg.env_regex[{field}]",
            ContactSensorSourceNodeCfg,
            {**base, field: value},
            ValueError,
            f"{field}.*/World/envs/env_",
        )
        for base, field, value in [
            ({}, "manipulated_object_contact_path", "/World/object/reposing_obj"),
            ({}, "target_object_contact_path", "/World/board/board"),
            ({}, "target_object_contact_paths", ("World/envs/env_.*/board/board",)),
            (RECEPTACLE, "receptacle_contact_paths", ("/World/envs/board",)),
            (
                RECEPTACLE,
                "receptacle_contact_filter_paths",
                (ENV_PATH + "Robot/.*", "/World/object"),
            ),
        ]
    ],
    (
        "ContactSensorSourceNodeCfg.target_paths_empty",
        ContactSensorSourceNodeCfg,
        {"target_object_contact_paths": ()},
        ValueError,
        "target_object_contact_paths is empty",
    ),
    (
        "ContactSensorSourceNodeCfg.target_path_xor_paths",
        ContactSensorSourceNodeCfg,
        {"target_object_contact_path": TARGET_PATH, "target_object_contact_paths": (TARGET_PATH,)},
        ValueError,
        "target_object_contact_path OR target_object_contact_paths",
    ),
    (
        "ContactSensorSourceNodeCfg.single_target",
        ContactSensorSourceNodeCfg,
        {"target_object_contact_paths": (TARGET_PATH, ENV_PATH + "board_1/board")},
        ValueError,
        "2 target_object_contact_paths need the target_instance input",
    ),
    (
        "ContactSensorSourceNodeCfg.receptacle_needs_filter_paths",
        ContactSensorSourceNodeCfg,
        {**RECEPTACLE, "receptacle_contact_filter_paths": None},
        ValueError,
        "receptacle_contact_filter_paths is required",
    ),
    (
        "ContactSensorSourceNodeCfg.receptacle_needs_a_path",
        ContactSensorSourceNodeCfg,
        {**RECEPTACLE, "target_object_contact_path": None},
        ValueError,
        "no receptacle_contact_paths and no target path",
    ),
    (
        "ContactSensorSourceNodeCfg.receptacle_needs_filter_count",
        ContactSensorSourceNodeCfg,
        {**RECEPTACLE, "expected_receptacle_filter_count": None},
        ValueError,
        "expected_receptacle_filter_count is required",
    ),
    *[
        (
            f"ContactSensorSourceNodeCfg.receptacle_off[{field}]",
            ContactSensorSourceNodeCfg,
            {field: value},
            ValueError,
            "compute_receptacle_unwanted_contact is off",
        )
        for field, value in [
            ("receptacle_contact_paths", (TARGET_PATH,)),
            ("receptacle_contact_filter_paths", RECEPTACLE["receptacle_contact_filter_paths"]),
            ("expected_receptacle_filter_count", 2),
        ]
    ],
    (
        "ContactForcesObsNodeCfg.nonempty_names",
        ContactForcesObsNodeCfg,
        {"finger_order": ()},
        ValueError,
        "finger_order must contain nonempty finger names",
    ),
    (
        "ContactForcesObsNodeCfg.unique_names",
        ContactForcesObsNodeCfg,
        {"finger_order": ("index", "index")},
        ValueError,
        "finger_order must contain unique finger names",
    ),
    *[
        (
            f"ContactPenaltyNodeCfg.shaped_requires[{field}]",
            ContactPenaltyNodeCfg,
            {**shaped, field: None},
            ValueError,
            f"ContactPenaltyNodeCfg.*{field}",
        )
        for field in ("rich_region_size", "reduction_scalar")
        for shaped in ({}, {"use_shaped": True})
    ],
    (
        "ContactForcePenaltyNodeCfg.force_input_kind",
        ContactForcePenaltyNodeCfg,
        {"force_input_kind": "bad"},
        ValueError,
        "force_input_kind must be 'vector' or 'magnitude'",
    ),
    (
        "ContactForcePenaltyNodeCfg.aggregation",
        ContactForcePenaltyNodeCfg,
        {"aggregation": "bad"},
        ValueError,
        "aggregation must be 'max', 'sum', or 'mean'",
    ),
    *[
        (
            f"ContactForcePenaltyNodeCfg.non_negative[{field}]",
            ContactForcePenaltyNodeCfg,
            {field: -1.0},
            ValueError,
            f"{field} must be non-negative",
        )
        for field in ("force_threshold", "final_scale", "adr_start")
    ],
    (
        "ContactForcePenaltyNodeCfg.adr_span",
        ContactForcePenaltyNodeCfg,
        {"adr_end": 20.0},
        ValueError,
        "adr_end must be greater than adr_start",
    ),
    (
        "ContactForcePenaltyNodeCfg.max_penalty",
        ContactForcePenaltyNodeCfg,
        {"max_penalty": 0.0},
        ValueError,
        "max_penalty must be positive",
    ),
    (
        "FingertipPosContactFlatNodeCfg.num_fingertips_positive",
        FingertipPosContactFlatNodeCfg,
        {"num_fingertips": 0, "contact_indices": ()},
        ValueError,
        "num_fingertips must be positive",
    ),
    (
        "FingertipPosContactFlatNodeCfg.one_index_per_fingertip",
        FingertipPosContactFlatNodeCfg,
        {"contact_indices": (0, 1)},
        ValueError,
        "one entry per fingertip",
    ),
    (
        "FingertipPosContactFlatNodeCfg.index_type[negative]",
        FingertipPosContactFlatNodeCfg,
        {"num_fingertips": 1, "contact_indices": (-1,)},
        ValueError,
        "non-negative integers",
    ),
    *[
        (
            f"FingertipPosContactFlatNodeCfg.index_type[{label}]",
            FingertipPosContactFlatNodeCfg,
            {"num_fingertips": 1, "contact_indices": (index,)},
            TypeError,
            "contact_indices: expected .*got tuple",
        )
        for label, index in [("bool", True), ("float", 1.0)]
    ],
    (
        "HandAuxNodeCfg.num_fingertips_positive",
        HandAuxNodeCfg,
        {"num_fingertips": 0},
        ValueError,
        "num_fingertips must be positive",
    ),
    # nodes/scene/
    (
        "ArticulationSourceNodeCfg.joint_rand_shapes",
        ArticulationSourceNodeCfg,
        {"joint_rand_lower": [0.0, 0.0], "joint_rand_upper": [1.0]},
        ValueError,
        "joint_rand_lower/upper must match in shape",
    ),
    (
        "ArticulationSourceNodeCfg.joint_rand_inner_shapes",
        ArticulationSourceNodeCfg,
        {"joint_rand_lower": ((0.0, 0.0), (0.0, 0.0)), "joint_rand_upper": ((1.0,), (1.0,))},
        TypeError,
        "joint_rand_lower: expected .*got tuple",
    ),
    (
        "PrimitiveObjectSourceNodeCfg.shape_type",
        PrimitiveObjectSourceNodeCfg,
        {"primitive_shapes": (("torus", {"radius": 0.05}),)},
        ValueError,
        "Unknown primitive shape type: torus",
    ),
    *[
        (f"{cls.__name__}.local_geometry[{label}]", cls, changes, ValueError, match)
        for cls in (PrimitiveObjectSourceNodeCfg, MeshObjectSourceNodeCfg)
        for label, changes, match in [
            (
                "points_without_seed",
                {"pointcloud_num_points": 5},
                "pointcloud_num_points and pointcloud_seed",
            ),
            (
                "seed_without_points",
                {"pointcloud_seed": 0},
                "pointcloud_num_points and pointcloud_seed",
            ),
            (
                "points_positive",
                {"pointcloud_num_points": 0, "pointcloud_seed": 0},
                "pointcloud_num_points must be > 0",
            ),
            (
                "keypoint_half_extent",
                {"keypoint_half_extent": 0.0},
                "keypoint_half_extent must be > 0",
            ),
        ]
    ],
    (
        "MeshObjectSourceNodeCfg.usd_subprim_path_type",
        MeshObjectSourceNodeCfg,
        {"usd_subprim_path": 1},
        TypeError,
        "usd_subprim_path: expected .*got int 1",
    ),
    (
        "MeshObjectSourceNodeCfg.usd_subprim_path_absolute",
        MeshObjectSourceNodeCfg,
        {"usd_path": "object.usd", "usd_subprim_path": "World/Male"},
        ValueError,
        "must be an absolute prim path",
    ),
    (
        "MeshObjectSourceNodeCfg.usd_subprim_path_needs_usd_path",
        MeshObjectSourceNodeCfg,
        {"usd_subprim_path": "/World/Male"},
        ValueError,
        "usd_subprim_path='/World/Male' needs usd_path",
    ),
    *[
        (
            f"MeshObjectSourceNodeCfg.usd_subprim_path_refuses[{label}]",
            MeshObjectSourceNodeCfg,
            {"usd_path": "object.usd", "usd_subprim_path": "/World/Male", **changes},
            ValueError,
            match,
        )
        for label, changes, match in [
            ("per_env", {"spawn_objects_per_env": True}, "spawns on the clone-plan path only"),
            ("newton_warp", {"renderer_type": "newton_warp"}, "has no newton_warp material"),
        ]
    ],
    (
        "MeshObjectSourceNodeCfg.newton_collider_type",
        MeshObjectSourceNodeCfg,
        {"newton_collider": "convexHull"},
        TypeError,
        "newton_collider: expected .*AuthoredMeshHull .*CommittedConvexParts, got str",
    ),
    *[
        (
            f"MeshObjectSourceNodeCfg.convex_parts_need_one_file[{label}]",
            MeshObjectSourceNodeCfg,
            {"newton_collider": CommittedConvexParts("/parts/manifest.json"), **changes},
            ValueError,
            "needs the whole usd_path spawned",
        )
        for label, changes in [
            ("library", {}),
            ("subprim", {"usd_path": "object.usd", "usd_subprim_path": "/World/Male"}),
        ]
    ],
    (
        "MeshObjectSourceNodeCfg.usd_path_replaces_objects_dir",
        MeshObjectSourceNodeCfg,
        {"usd_path": "object.usd", "objects_dir": "objects"},
        ValueError,
        "objects.dir='objects' are both set",
    ),
    *[
        (
            f"MeshObjectSourceNodeCfg.lift_centre_required[{knob}]",
            MeshObjectSourceNodeCfg,
            {knob: None},
            ValueError,
            f"MeshObjectSourceNodeCfg: required cfg field.*{knob}",
        )
        for knob in LIFT_CENTRE
    ],
    (
        "MeshObjectSourceNodeCfg.lift_physics_needs_base_quat",
        MeshObjectSourceNodeCfg,
        {"linear_damping": 0.1},
        ValueError,
        "linear_damping set without a spawn_frame or a lift_base_quat",
    ),
    (
        "MeshObjectSourceNodeCfg.lift_base_quat_needs_physics",
        MeshObjectSourceNodeCfg,
        {"lift_base_quat": UNIT_QUAT},
        ValueError,
        "required cfg field.*object_contact_offset",
    ),
    (
        "MeshObjectSourceNodeCfg.lift_base_quat_unit",
        MeshObjectSourceNodeCfg,
        {"lift_base_quat": (0.0, 0.0, 0.0, 2.0), **PEG_PHYSICS},
        ValueError,
        "lift_base_quat must be a unit XYZW quaternion",
    ),
    *[
        (
            f"MeshObjectSourceNodeCfg.lift_base_quat_finite[{label}]",
            MeshObjectSourceNodeCfg,
            {"lift_base_quat": (0.0, 0.0, value, 1.0), **PEG_PHYSICS},
            ValueError,
            rf"lift_base_quat must be a unit XYZW quaternion.*\(norm {value}\)",
        )
        for label, value in [("nan", math.nan), ("inf", math.inf)]
    ],
    (
        "MeshObjectSourceNodeCfg.frame_needs_physics",
        MeshObjectSourceNodeCfg,
        {**FRAME, "max_angular_velocity": None},
        ValueError,
        "required cfg field.*max_angular_velocity",
    ),
    *[
        (
            f"MeshObjectSourceNodeCfg.frame_refuses[{knob}]",
            MeshObjectSourceNodeCfg,
            {**FRAME, knob: value},
            ValueError,
            f"{knob} set with a spawn_frame",
        )
        for knob, value in [*LIFT_CENTRE.items(), ("lift_base_quat", UNIT_QUAT)]
    ],
    (
        "MeshObjectSourceNodeCfg.mated_frame_follows_no_table",
        MeshObjectSourceNodeCfg,
        {**FRAME, "spawn_frame": spawn_frame(follow=True, mated=True)},
        ValueError,
        "mated_anchor with follow_table_translation",
    ),
    *[
        (
            f"MeshObjectSourceNodeCfg.catalog_is_one_source[{field}]",
            MeshObjectSourceNodeCfg,
            {"object_catalog_path": "catalog.json", **changes},
            ValueError,
            f"object_catalog_path and {field} are both set",
        )
        for field, changes in [
            ("usd_path", {"usd_path": "object.usd"}),
            ("lift_base_quat", {"lift_base_quat": UNIT_QUAT, **PEG_PHYSICS}),
            ("keypoint_half_extent", {"keypoint_half_extent": 0.05}),
        ]
    ],
    (
        "MeshObjectSourceNodeCfg.spawn_table_half_extents[non_positive]",
        MeshObjectSourceNodeCfg,
        {"spawn_table_half_extents_m": (0.3, 0.0)},
        ValueError,
        "spawn_table_half_extents_m must be two positive",
    ),
    (
        "MeshObjectSourceNodeCfg.spawn_table_half_extents[one_value]",
        MeshObjectSourceNodeCfg,
        {"spawn_table_half_extents_m": (0.3,)},
        TypeError,
        "spawn_table_half_extents_m: expected .*got tuple",
    ),
    (
        "MeshObjectSourceNodeCfg.object_names_need_a_catalog",
        MeshObjectSourceNodeCfg,
        {"object_names": ("peg",)},
        ValueError,
        "object_names requires object_catalog_path",
    ),
    (
        "MeshObjectSourceNodeCfg.object_names_nonempty",
        MeshObjectSourceNodeCfg,
        {"object_catalog_path": "catalog.json", "object_names": ()},
        ValueError,
        "object_names must not be empty",
    ),
    (
        "MeshObjectSourceNodeCfg.object_names_unique",
        MeshObjectSourceNodeCfg,
        {"object_catalog_path": "catalog.json", "object_names": ("peg", "peg")},
        ValueError,
        "object_names must be unique",
    ),
    (
        "CameraSourceNodeCfg.name_nonempty",
        CameraSourceNodeCfg,
        {"name": ""},
        ValueError,
        "CameraSourceNodeCfg.name must be a non-empty str",
    ),
    (
        "CameraSourceNodeCfg.flip_recognized",
        CameraSourceNodeCfg,
        {"flip": "horizontal"},
        ValueError,
        "flip 'horizontal' not recognized",
    ),
    (
        "CameraSourceNodeCfg.mount_jitter_recognized",
        CameraSourceNodeCfg,
        {"mount_jitter": "euler"},
        ValueError,
        "mount_jitter 'euler' not recognized",
    ),
    (
        "CameraSourceNodeCfg.depth_flip_not_vertical",
        CameraSourceNodeCfg,
        {"data_types": ("depth",), "flip": "vertical"},
        ValueError,
        "flip 'vertical' not recognized",
    ),
    (
        "CameraSourceNodeCfg.pose",
        CameraSourceNodeCfg,
        {"pos": (0.0, 0.0)},
        TypeError,
        "pos: expected .*got tuple",
    ),
    *[
        (f"CameraSourceNodeCfg.{label}", CameraSourceNodeCfg, changes, ValueError, match)
        for label, changes, match in [
            (
                "intrinsics_pair[matrix]",
                {"intrinsic_matrix": K},
                "intrinsic_matrix and intrinsics_source_resolution come together",
            ),
            (
                "intrinsics_pair[resolution]",
                {"intrinsics_source_resolution": (160, 120)},
                "intrinsic_matrix and intrinsics_source_resolution come together",
            ),
            ("focal_length_positive", {"focal_length_mm": 0.0}, "focal_length_mm must be positive"),
            (
                "aperture_positive",
                {"horizontal_aperture_mm": -1.0},
                "horizontal_aperture_mm must be positive",
            ),
            ("depth_clip_far_positive", {"depth_clip_far": 0.0}, "depth_clip_far must be positive"),
            (
                "depth_clip_far_nan",
                {"depth_clip_far": float("nan")},
                "depth_clip_far must be positive and finite",
            ),
            (
                "depth_clip_far_inf",
                {"depth_clip_far": float("inf")},
                "depth_clip_far must be positive and finite",
            ),
            (
                "mask_within_clip",
                {"mask_depth_threshold": 2.5},
                "mask_depth_threshold must be None or within",
            ),
            ("data_types_nonempty", {"data_types": ()}, "data_types must be non-empty"),
            (
                "data_types_known",
                {"data_types": ("rgb", "depht")},
                "data_types contains unknown modalities",
            ),
        ]
    ],
    (
        "CameraSourceNodeCfg.intrinsics_3x3",
        CameraSourceNodeCfg,
        {**MEASURED_K, "intrinsic_matrix": K[:2]},
        ValueError,
        "Camera intrinsic matrix must be a numeric 3x3 matrix",
    ),
    (
        "CameraSourceNodeCfg.intrinsics_lens",
        CameraSourceNodeCfg,
        {**MEASURED_K, "intrinsic_matrix": ((-100.0, 0.0, 79.5), K[1], K[2])},
        ValueError,
        "Camera K requires finite positive focal lengths",
    ),
    (
        "CameraSourceNodeCfg.intrinsics_source_resolution",
        CameraSourceNodeCfg,
        {**MEASURED_K, "intrinsics_source_resolution": (0, 120)},
        ValueError,
        "source_resolution must contain positive integer width and height",
    ),
    *[
        (
            f"TableSourceNodeCfg.nonempty[{field}]",
            TableSourceNodeCfg,
            {field: ""},
            ValueError,
            f"TableSourceNodeCfg.{field} is required",
        )
        for field in ("world_yaml_name", "table_usd")
    ],
    (
        "MeshObjectSourceNodeCfg.rest_pose_bank_needs_table_half_extents",
        MeshObjectSourceNodeCfg,
        {"rest_pose_bank_paths": ("bank.npz",)},
        ValueError,
        "MeshObjectSourceNodeCfg: rest_pose_bank_paths needs table_half_extents",
    ),
    *[
        (
            f"MeshObjectSourceNodeCfg.rest_pose_bank_reference[{label}]",
            MeshObjectSourceNodeCfg,
            {"rest_pose_bank_paths": (path,), "table_half_extents": (0.5, 0.5, 0.0127)},
            ValueError,
            message,
        )
        for label, path, message in [
            (
                "relative",
                "rest_poses/bank.npz",
                r"rest_pose_bank_paths: 'rest_poses/bank\.npz' must be an asset-tree://<tree>/<path>",
            ),
            (
                "escaping",
                "asset-tree://rest_poses/../bank.npz",
                "asset-tree://rest_poses/../bank.npz",
            ),
        ]
    ],
    (
        "contact_sensor.ContactSensorSourceNodeCfg.target_path_xor_paths",
        SceneContactSensorSourceNodeCfg,
        {"target_object_contact_path": TARGET_PATH, "target_object_contact_paths": [TARGET_PATH]},
        ValueError,
        "give target_object_contact_path OR target_object_contact_paths",
    ),
]


# Every program cfg field without a default, by class: the task states each one, so the
# dataclass refuses a cfg that omits it before ``__post_init__`` runs.
REQUIRED: dict[type, tuple[str, ...]] = {
    ContactSensorSourceNodeCfg: (
        "finger_bodies",
        "robot_prim_name",
        "manipulated_object_contact_path",
        "contact_force_threshold",
        "expected_manipulated_object_filter_count",
    ),
    ContactForcesObsNodeCfg: ("finger_order",),
    ContactPenaltyNodeCfg: ("scale",),
    ContactForcePenaltyNodeCfg: (
        "force_input_kind",
        "aggregation",
        "force_threshold",
        "final_scale",
        "adr_start",
        "adr_end",
    ),
    ContactBinaryNodeCfg: ("threshold",),
    FingertipPosContactFlatNodeCfg: ("num_fingertips", "contact_indices"),
    HandAuxNodeCfg: ("num_fingertips",),
    fabric.FabricNodeCfg: (
        "robot_config",
        "dt",
        "decimation",
        "time_dilation",
        "integration_period",
        "max_step_dt",
        "world_name",
        "camera_collisions",
        "eager",
    ),
    fabric.FabricTargetsNodeCfg: ("time_dilation",),
    fixture.FixtureSourceNodeCfg: (
        "entity_name",
        "board_prim_name",
        "usd_path",
        "usd_subprim_path",
        "board_pos",
        "board_rot",
        "board_scale_min",
        "board_scale_max",
        "collision_enabled",
        "contact_offset",
        "follow_table_translation",
        "seat_pos_local",
        "seat_quat_local",
        "insertion_axis_local",
    ),
    fixture.SceneSpawnOffsetsNodeCfg: (
        "peg_nominal_xy",
        "board_nominal_xy",
        "peg_footprint_xy_size",
        "board_footprint_xy_size",
        "rejection_sampling_max_tries",
        "rejection_sampling_padding",
    ),
    goal.HeldPathFractionNodeCfg: ("path_step", "num_adr_increments"),
    goal.InsertionGoalNodeCfg: (
        "final_goal_offset",
        "goal_quat",
        "above_height",
        "initial_goal_height",
        "midpoint_increment",
        "max_increment",
        "num_adr_increments",
        "tolerance_initial",
        "tolerance_final",
        "anneal_goal_path",
    ),
    gripper.HomeCenteredActionTargetsNodeCfg: ("arm_idx",),
    gripper.GatedExpRewardNodeCfg: ("gate_sharpness",),
    gripper.GraspRewardNodeCfg: (
        "near_weight",
        "contact_weight",
        "gate_sharpness",
        "close_ref",
        "finger_fk_indices",
        "contact_force_ref",
        "closure_cap",
        "lifted_gate_sharpness",
        "lifted_gate_floor",
    ),
    gripper.ObjectSupportHeightNodeCfg: ("world_yaml_name",),
    gripper.ActionRatePenaltyNodeCfg: ("weight",),
    gripper.DeadbandContactPenaltyNodeCfg: ("force_deadband_n",),
    gripper.FingerContactSourceNodeCfg: ("finger_bodies", "robot_prim_name"),
    keypoint.GraspFrameNodeCfg: ("base_rotation", "z_offset"),
    keypoint.KeypointNodeCfg: ("half_extents",),
    kinematics.FKBodyPoseNodeCfg: ("link_names",),
    kinematics.FKRuntimeNodeCfg: ("point_offsets",),
    kinematics.PalmPoseFromFKNodeCfg: ("palm_index", "control_frame"),
    kinematics.PalmPoseNodeCfg: ("palm_index",),
    mesh.MeshDistanceSourceNodeCfg: ("prim_regexes",),
    reposing.ContactGatedReposingRewardNodeCfg: ("contact_gate_threshold", "good_contact_weight"),
    reposing.RelativeArmAbsoluteHandActionMappingNodeCfg: ("max_delta", "num_arm_joints"),
    reposing.ResamplingGoalNodeCfg: (
        "x_range",
        "y_range",
        "z_range",
        "roll_range",
        "pitch_range",
        "yaw_range",
        "resample_threshold",
    ),
    tactile.SharpaTactileSourceNodeCfg: (
        "finger_bodies",
        "finger_order",
        "blur",
        "max_distance",
        "cpd_max_dist",
        "correction_scale",
        "pts_offsets",
        "offset_pos",
        "offset_rot_xyzw",
        "pattern_resolution",
        "pattern_size",
        "robot_prim_name",
        "resolution_step",
        "target_mesh_prim_expr",
        "contact_threshold_uint8",
    ),
    clutter_tactile.ClutterTactileSourceNodeCfg: (
        "finger_bodies",
        "finger_order",
        "blur",
        "max_distance",
        "cpd_max_dist",
        "correction_scale",
        "pts_offsets",
        "offset_pos",
        "offset_rot_xyzw",
        "pattern_resolution",
        "pattern_size",
        "robot_prim_name",
        "resolution_step",
        "target_mesh_prim_expr",
        "contact_threshold_uint8",
    ),
    tactile.TactileAnchorNodeCfg: ("finger_order",),
    tactile.TactilePreprocNodeCfg: ("blur", "resolution_step"),
    gaze.GazeActionSplitNodeCfg: ("robot_action_dim",),
    gaze.SoftwareGazeNodeCfg: ("step_size", "gaze_limit", "step_dt", "field_radius_deg"),
    gaze.GazeTeacherNodeCfg: ("camera_model", "field_radius_deg", "step_size", "gaze_limit"),
    frozen_vision_encoder.FoveatedEncoderNodeCfg: (
        "weights",
        "retina_fov_deg",
        "cmf_a_deg",
        "foveated_res",
        "patch_size",
        "embed_dim",
        "compile",
    ),
    frozen_vision_encoder.ImageEncoderNodeCfg: (
        "weights",
        "img_height",
        "img_width",
        "patch_size",
        "embed_dim",
        "compile",
    ),
    clutter.TableRelativeGoalNodeCfg: (
        "x_center",
        "y_center",
        "table_x_center",
        "table_y_center",
        "height_above_table",
        "robot_height",
    ),
    clutter.ClutterStateNodeCfg: ("robot_height",),
    clutter.TargetMeshDistanceNodeCfg: ("max_depth", "robot_height"),
    ADRStepperNodeCfg: tuple(ADR_BOUNDARY),
    ArticulationSourceNodeCfg: ("reset_robots_on_first_only", "robot_cfg"),
    CameraSourceNodeCfg: (
        "name",
        "parent_link",
        "pos",
        "quat_xyzw",
        "data_types",
        "img_width",
        "img_height",
        "focal_length_mm",
        "horizontal_aperture_mm",
        "intrinsic_matrix",
        "intrinsics_source_resolution",
        "lens",
        "depth_clip_far",
        "mask_depth_threshold",
        "flip",
        "rand_rot_range_deg",
        "rand_pos_range_m",
        "mount_jitter",
        "renderer_cfg",
    ),
    FoveatedCameraSourceNodeCfg: (
        "name",
        "pos",
        "quat_xyzw",
        "camera_model",
        "cmf_a_deg",
        "foveated_res",
        "pool_enabled",
        "pool_res_mult",
        "clipping_range",
        "rand_pos_range_m",
        "rand_rot_range_deg",
        "renderer_cfg",
    ),
    RetinaSamplerNodeCfg: (
        "camera_model",
        "cmf_a_deg",
        "foveated_res",
        "pool_enabled",
        "pool_res_mult",
    ),
    ClutterObjectSourceNodeCfg: (
        "entity_name",
        "num_objects",
        "seed",
        "color",
        "reach_x",
        "reach_y",
        "table_edge_margin",
        "table_half_extents",
        "min_separation",
        "density",
    ),
    SceneContactSensorSourceNodeCfg: ("finger_bodies",),
    MeshObjectSourceNodeCfg: ("spawn_objects_per_env", "newton_collider", "usd_subprim_path"),
    PrimitiveObjectSourceNodeCfg: tuple(LIFT_CENTRE),
    TableSourceNodeCfg: ("world_yaml_name", "table_usd", "max_trans", "max_z_rotation"),
    VisualRandomizationNodeCfg: (
        "table_shader_subpath",
        "dome_light_per_env",
        "dome_light_texture_width_px",
        "num_adr_increments",
    ),
    GroundPlaneNodeCfg: ("visible",),
    LightingNodeCfg: ("dome_per_env",),
    task_episode.SuccessStreakNodeCfg: ("threshold", "steps", "num_adr_increments", "advancement"),
    task_randomization.NoiseNodeCfg: ("mode",),
    task_success.ObjectStateNodeCfg: ("robot_height",),
    task_success.OutOfBoundsNodeCfg: ("z_min",),
    task_rewards.QuadPenaltyNodeCfg: ("hand_slice", "target_q"),
    task_actions.RelativeActionTargetsNodeCfg: ("num_arm_joints",),
    task_success.TerminationAggregatorNodeCfg: ("truncate_on_success",),
    task_episode.TimeInSuccessNodeCfg: ("dt",),
    task_rewards.TrueObjectiveNodeCfg: ("max_adr_level",),
    obs_geometry.Hand2ObjectObsNodeCfg: ("num_points_per_arm",),
    obs_images.ImagePreprocNodeCfg: ("flip", "frame_height"),
    delay.ObservationDelayNodeCfg: (
        "channels",
        "delay_steps",
        "delay_fraction",
        "lane_fractions",
        "capacity",
    ),
    delay.CameraDelayNodeCfg: (
        "channels",
        "delay_steps",
        "delay_fraction",
        "lane_fractions",
        "capacity",
        "channel_lanes",
    ),
    delay.TactileDelayNodeCfg: (
        "channels",
        "delay_steps",
        "delay_fraction",
        "lane_fractions",
        "capacity",
    ),
    delay.DelaySelectNodeCfg: ("channels",),
    obs_robot_state.JointSliceNodeCfg: ("joint_slice",),
    obs_robot_state.NominalDeltaNodeCfg: ("arm_joint_slice",),
    param_adr.ADRFractionNodeCfg: ("num_adr_increments",),
    param_adr.ADRValueProviderNodeCfg: ("adr_custom_cfg_dict", "num_adr_increments"),
    obs_geometry.MeshPointDistanceNodeCfg: ("max_depth",),
    param_params.StaticParameterNodeCfg: ("static_params_dict",),
    param_params.WrenchNodeCfg: ("dist_threshold", "trigger_every"),
}

# Required fields whose None is a choice the task states (no mount link, no measured K, no
# masks, headless renderer): omitted, they fail like any required field; stated as None, they build.
REQUIRED_NULLABLE: dict[type, tuple[str, ...]] = {
    fabric.FabricNodeCfg: ("camera_collisions",),
    CameraSourceNodeCfg: (
        "parent_link",
        "intrinsic_matrix",
        "intrinsics_source_resolution",
        "mask_depth_threshold",
        "renderer_cfg",
    ),
    VisualRandomizationNodeCfg: ("dome_light_texture_width_px",),
    # The seed is None until the env stack assigns it; the node refuses None, not its cfg.
    ClutterObjectSourceNodeCfg: ("seed",),
}


# Fields required only under a condition (``require_cfg`` in ``__post_init__``): a VALID cfg that sets
# the condition and states the field as None names the class and the field.
CONDITIONAL_FIELDS = {
    kinematics.ConstantsNodeCfg: ("object_goal",),
    task_success.OutOfBoundsNodeCfg: ("x_min", "x_max", "y_min", "y_max"),
}

VALUE_CASES = [
    (
        fixture.FixtureSourceNodeCfg,
        {"usd_subprim_path": 1},
        TypeError,
        "usd_subprim_path: expected .*got int 1",
    ),
    (
        fixture.FixtureSourceNodeCfg,
        {"usd_subprim_path": "relative"},
        ValueError,
        "absolute prim path",
    ),
    *[
        (fixture.FixtureSourceNodeCfg, {field: ()}, TypeError, field + ": expected .*got tuple")
        for field in (
            "board_pos",
            "board_rot",
            "seat_pos_local",
            "seat_quat_local",
            "insertion_axis_local",
        )
    ],
    *[
        (
            fixture.FixtureSourceNodeCfg,
            {field: (0.0, 0.0, 0.0, 0.0)},
            ValueError,
            field + ".*unit XYZW",
        )
        for field in ("board_rot", "seat_quat_local")
    ],
    (fixture.FixtureSourceNodeCfg, {"board_scale_min": 0.0}, ValueError, "scale range"),
    (fixture.FixtureSourceNodeCfg, {"board_scale_max": 0.5}, ValueError, "scale range"),
    (
        fixture.FixtureSourceNodeCfg,
        {"insertion_axis_local": (0.0, 0.0, 0.0)},
        ValueError,
        "non-zero direction",
    ),
    (
        fixture.FixtureSourceNodeCfg,
        {"diffuse_tint": (0.0,)},
        TypeError,
        "diffuse_tint: expected .*got tuple",
    ),
    *[
        (
            fixture.SceneSpawnOffsetsNodeCfg,
            {field: (0.0,)},
            TypeError,
            field + ": expected .*got tuple",
        )
        for field in (
            "peg_nominal_xy",
            "board_nominal_xy",
            "peg_footprint_xy_size",
            "board_footprint_xy_size",
        )
    ],
    (
        fixture.SceneSpawnOffsetsNodeCfg,
        {"rejection_sampling_max_tries": -1},
        ValueError,
        "max_tries must be >= 0",
    ),
    (
        goal.InsertionGoalNodeCfg,
        {"final_goal_offset": ()},
        TypeError,
        "final_goal_offset: expected .*got tuple",
    ),
    (goal.InsertionGoalNodeCfg, {"goal_quat": ()}, TypeError, "goal_quat: expected .*got tuple"),
    (
        goal.InsertionGoalNodeCfg,
        {"midpoint_increment": 0},
        ValueError,
        "0 < midpoint_increment < max_increment",
    ),
    (goal.InsertionGoalNodeCfg, {"max_increment": 51}, ValueError, "exceeds num_adr_increments"),
    (
        goal.HeldPathFractionNodeCfg,
        {"num_adr_increments": 0},
        ValueError,
        "curriculum length must be positive",
    ),
    (
        keypoint.KeypointNodeCfg,
        {"half_extents": ()},
        TypeError,
        "half_extents: expected .*got tuple",
    ),
    *[
        (
            keypoint.KeypointFlatNodeCfg,
            {"keypoint_indices": value},
            ValueError,
            "nonempty tuple of unique nonnegative ints",
        )
        for value in ((), (-1,), (0, 0))
    ],
    *[
        (
            keypoint.KeypointFlatNodeCfg,
            {"keypoint_indices": value},
            TypeError,
            "keypoint_indices: expected .*got",
        )
        for value in ([], (True,), (1.5,))
    ],
    (
        keypoint.GraspFrameNodeCfg,
        {"base_rotation": ()},
        TypeError,
        "base_rotation: expected .*got tuple",
    ),
    (kinematics.FKBodyPoseNodeCfg, {"link_names": ()}, ValueError, "at least one link"),
    (
        kinematics.FKRuntimeNodeCfg,
        {"point_offsets": (FkPointOffsetCfg("finger", "gripper", (0.0, 0.0, -0.032)),) * 2},
        ValueError,
        r"point bodies \['finger'\] are named more than once",
    ),
    (mesh.MeshDistanceSourceNodeCfg, {"prim_regexes": ()}, ValueError, "at least one body"),
    (mesh.MeshDistanceSourceNodeCfg, {"max_depth": 0.0}, ValueError, "max_depth must be > 0"),
    *[
        (
            obs_geometry.MeshPointDistanceNodeCfg,
            {"max_depth": value},
            ValueError,
            "max_depth must be positive and finite",
        )
        for value in (0.0, -1.0, float("nan"), float("inf"))
    ],
    *[
        (reposing.ResamplingGoalNodeCfg, {field: value}, ValueError, field + ".*" + message)
        for field in ("x_range", "y_range", "z_range", "roll_range", "pitch_range", "yaw_range")
        for value, message in [
            ((1.0, 0.0), "finite with lo <= hi"),
            ((0.0, float("inf")), "finite with lo <= hi"),
        ]
    ],
    *[
        (
            reposing.ResamplingGoalNodeCfg,
            {field: value},
            TypeError,
            field + ": expected .*got tuple",
        )
        for field in ("x_range", "y_range", "z_range", "roll_range", "pitch_range", "yaw_range")
        for value in ((), (True, 1.0))
    ],
    (
        reposing.ResamplingGoalNodeCfg,
        {"resample_threshold": float("nan")},
        ValueError,
        "resample_threshold must be a finite number",
    ),
    *[
        (
            reposing.ResamplingGoalNodeCfg,
            {"resample_threshold": value},
            TypeError,
            "resample_threshold: expected .*got",
        )
        for value in (True, "bad")
    ],
    *[
        (
            reposing.RelativeArmAbsoluteHandActionMappingNodeCfg,
            {"max_delta": value},
            ValueError,
            "max_delta must be positive and finite",
        )
        for value in (0.0, float("inf"))
    ],
    *[
        (
            reposing.RelativeArmAbsoluteHandActionMappingNodeCfg,
            {"max_delta": value},
            TypeError,
            "max_delta: expected .*got",
        )
        for value in (False, "bad")
    ],
    *[
        (
            tactile.SharpaTactileSourceNodeCfg,
            {"finger_order": value},
            ValueError,
            "finger_order must name each finger once",
        )
        for value in ((), ("index", "index"))
    ],
    (
        tactile.SharpaTactileSourceNodeCfg,
        {"finger_bodies": {}},
        ValueError,
        "name different fingers",
    ),
    (
        tactile.SharpaTactileSourceNodeCfg,
        {"finger_bodies": {"unknown": "body"}, "finger_order": ("unknown",)},
        ValueError,
        "no TacMap map",
    ),
    (
        tactile.SharpaTactileSourceNodeCfg,
        {"resolution_step": 0},
        ValueError,
        "resolution_step must be a positive int",
    ),
    *[
        (
            tactile.SharpaTactileSourceNodeCfg,
            {"resolution_step": value},
            TypeError,
            "resolution_step: expected .*got",
        )
        for value in (True, 1.5)
    ],
    (
        tactile.SharpaTactileSourceNodeCfg,
        {"target_mesh_prim_expr": "/World/object"},
        ValueError,
        "tactile paths are per env",
    ),
    *[
        (
            tactile.SharpaTactileSourceNodeCfg,
            {field: value},
            ValueError,
            field + " must be positive finite",
        )
        for field in ("max_distance", "cpd_max_dist", "correction_scale", "pattern_resolution")
        for value in (0.0, -1.0, float("nan"), float("inf"))
    ],
    *[
        (
            tactile.SharpaTactileSourceNodeCfg,
            {"pattern_size": value},
            ValueError,
            "pattern_size must be positive finite",
        )
        for value in ((0.5, 0.0), (float("nan"), 0.5))
    ],
    *[
        (tactile.SharpaTactileSourceNodeCfg, {field: value}, ValueError, field + " must be finite")
        for field, value in [
            ("pts_offsets", float("nan")),
            ("offset_pos", (0.0, float("inf"), 0.0)),
            ("offset_rot_xyzw", (float("nan"),) * 4),
        ]
    ],
    (
        tactile.SharpaTactileSourceNodeCfg,
        {"offset_rot_xyzw": (0.0, 0.0, 0.0, 2.0)},
        ValueError,
        "offset_rot_xyzw.*unit XYZW",
    ),
    *[
        (
            tactile.TactileAnchorNodeCfg,
            {"finger_order": value},
            ValueError,
            "finger_order must name each finger once",
        )
        for value in ((), ("index", "index"))
    ],
    (
        tactile.TactilePreprocNodeCfg,
        {"resolution_step": 0},
        ValueError,
        "resolution_step must be a positive int",
    ),
    *[
        (
            tactile.TactilePreprocNodeCfg,
            {"resolution_step": value},
            TypeError,
            "resolution_step: expected .*got",
        )
        for value in (True, 4.0)
    ],
    (tactile.TactilePreprocNodeCfg, {"blur": 1}, TypeError, "blur: expected .*got"),
    *[
        (
            task_randomization.NoiseNodeCfg,
            {"mode": value},
            ValueError,
            "NoiseNodeCfg.mode=.*must be one of additive, so3",
        )
        for value in ("SO3", "", "normalized_additive")
    ],
    (
        task_success.OutOfBoundsNodeCfg,
        {"table_half_extents": (1.0,)},
        TypeError,
        "table_half_extents: expected .*got tuple",
    ),
    (
        task_success.OutOfBoundsNodeCfg,
        {"table_half_extents": (0.0, 1.0)},
        ValueError,
        "two positive half extents",
    ),
    (
        obs_images.ImagePreprocNodeCfg,
        {"flip": "bad"},
        ValueError,
        "flip must be 'none' or 'rotate180'",
    ),
    (
        obs_images.ImagePreprocNodeCfg,
        {"frame_height": 0},
        ValueError,
        "frame_height must be a positive int",
    ),
    *[
        (
            obs_images.ImagePreprocNodeCfg,
            {"frame_height": value},
            TypeError,
            "frame_height: expected .*got",
        )
        for value in (False, 1.5)
    ],
    (
        param_params.StaticParameterNodeCfg,
        {"static_params_dict": {"a": {"x": 1.0}, "b": {"x": 2.0}}},
        ValueError,
        "duplicate param name 'x'",
    ),
    (
        param_adr.ADRValueProviderNodeCfg,
        {"adr_custom_cfg_dict": {}},
        ValueError,
        "requires adr_custom_cfg_dict",
    ),
    (
        param_adr.ADRFractionNodeCfg,
        {"num_adr_increments": 0},
        ValueError,
        "curriculum length must be positive",
    ),
    (gripper.HomeCenteredActionTargetsNodeCfg, {"arm_idx": -1}, ValueError, "arm_idx must be >= 0"),
    *[
        (gripper.GraspRewardNodeCfg, {field: 0.0}, ValueError, f"{field} must be > 0")
        for field in ("close_ref", "contact_force_ref")
    ],
    (
        gripper.GraspRewardNodeCfg,
        {"lifted_gate_floor": 1.5},
        ValueError,
        "lifted_gate_floor must be in",
    ),
    (
        gripper.DeadbandContactPenaltyNodeCfg,
        {"force_deadband_n": -1.0},
        ValueError,
        "force_deadband_n must be >= 0",
    ),
    (
        gripper.FingerContactSourceNodeCfg,
        {"finger_bodies": {"left": "left_finger"}},
        ValueError,
        "parallel gripper has 2 fingers, got 1",
    ),
    (
        gripper.FingerContactSourceNodeCfg,
        {"finger_bodies": {"left": "left_finger", "right": ""}},
        ValueError,
        "finger 'right' has body ''",
    ),
    (
        VisualRandomizationNodeCfg,
        {"dome_light_texture_width_px": 0},
        ValueError,
        "dome_light_texture_width_px must be positive, got 0",
    ),
    (
        VisualRandomizationNodeCfg,
        {"dome_light_texture_width_px": 1024, "randomize_dome_light": False},
        ValueError,
        "dome_light_texture_width_px=1024 but randomize_dome_light=False",
    ),
]

ROWS.extend(
    (
        f"{cls.__module__}.{cls.__name__}.conditional[{field}]",
        cls,
        {field: None},
        ValueError,
        cls.__name__ + ".*" + field,
    )
    for cls, fields in CONDITIONAL_FIELDS.items()
    for field in fields
)
ROWS.extend(
    (f"{cls.__module__}.{cls.__name__}.{next(iter(changes))}[{index}]", cls, changes, exc, match)
    for index, (cls, changes, exc, match) in enumerate(VALUE_CASES)
)

DORMANT_OPTIONS = [
    (kinematics.ConstantsNodeCfg, dict(produce_object_goal=False, object_goal=None)),
    (
        task_success.OutOfBoundsNodeCfg,
        dict(
            z_min=0.0, table_half_extents=(0.5, 0.5), x_min=None, x_max=None, y_min=None, y_max=None
        ),
    ),
    (task_success.InSuccessRegionNodeCfg, dict(goal_tolerance=None)),
]


@pytest.mark.parametrize(("cls", "fields"), DORMANT_OPTIONS)
def test_inactive_options_remain_valid(cls: type[NodeCfg], fields: dict[str, ConfigValue]) -> None:
    cls(**{**VALID.get(cls, {}), **fields})


def test_program_cfg_classes_are_found() -> None:
    assert len(_program_cfg_classes()) == 109


@pytest.mark.parametrize("cls", _program_cfg_classes(), ids=_cfg_id)
def test_cfg_is_decorated_and_post_init_validates_types_first(cls: type[NodeCfg]) -> None:
    assert "__dataclass_fields__" in cls.__dict__, cls.__qualname__
    if "__post_init__" not in cls.__dict__:
        return
    tree = ast.parse(textwrap.dedent(inspect.getsource(cls.__post_init__)))
    body = tree.body[0].body
    if isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]
    expected = ast.parse("super().__post_init__()").body[0]
    assert ast.dump(body[0]) == ast.dump(expected), cls.__qualname__


def test_validated_cfg_runs_post_init_after_setting_fields() -> None:
    seen: dict[str, float] = {}

    @dataclass(kw_only=True)
    class ProbeCfg(NodeCfg):
        alpha: float

        def __post_init__(self) -> None:
            super().__post_init__()
            seen["alpha"] = self.alpha

    ProbeCfg(alpha=0.5)
    assert seen == {"alpha": 0.5}
    seen.clear()
    with pytest.raises(TypeError, match="ProbeCfg.alpha: expected float, got bool True"):
        ProbeCfg(alpha=True)
    assert seen == {}


def test_own_spawn_frame_fields_are_type_checked() -> None:
    frame = replace(spawn_frame(), follow_table_translation=1)
    match = r"MeshObjectSourceNodeCfg.spawn_frame.MeshSpawnFrame.follow_table_translation: expected bool, got int 1"
    with pytest.raises(TypeError, match=match):
        MeshObjectSourceNodeCfg(**{**VALID[MeshObjectSourceNodeCfg], **FRAME, "spawn_frame": frame})


def _callers(tree: ast.AST, callee: str) -> list[tuple[int, str]]:
    """``(line, enclosing function)`` of every ``callee(...)`` call in ``tree``."""
    calls = []

    def visit(node: ast.AST, function: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                visit(child, child.name)
                continue
            if (
                isinstance(child, ast.Call)
                and isinstance(child.func, ast.Name)
                and child.func.id == callee
            ):
                calls.append((child.lineno, function))
            visit(child, function)

    visit(tree, "<module>")
    return calls


def test_require_cfg_runs_only_in_post_init() -> None:
    """A required field is checked when its cfg is built, never when its node is made:
    ``require_cfg`` is called from a ``__post_init__`` or from a helper that only
    ``__post_init__`` methods call."""
    roots = [pathlib.Path(package.__file__).parent for package in PROGRAM_PACKAGES]
    trees = {
        path.relative_to(root.parent).as_posix(): ast.parse(path.read_text())
        for root in roots
        for path in sorted(root.rglob("*.py"))
    }
    offenders = []
    for name, tree in trees.items():
        for line, function in _callers(tree, "require_cfg"):
            if function == "__post_init__":
                continue
            callers = [
                (other, *call)
                for other, other_tree in trees.items()
                for call in _callers(other_tree, function)
            ]
            if not callers:
                offenders.append(f"{name}:{line} in {function}, not a __post_init__")
            offenders += [
                f"{name}:{line} in {function}, called from {other}:{at} in {caller}"
                for other, at, caller in callers
                if caller != "__post_init__"
            ]
    assert not offenders, offenders


@pytest.mark.parametrize("cls", list(VALID), ids=_cfg_id)
def test_valid_field_set_builds(cls: type) -> None:
    cls(**VALID[cls])


def _no_default_fields(cls: type) -> tuple[str, ...]:
    return tuple(
        f.name
        for f in dataclass_fields(cls)
        if f.default is MISSING and f.default_factory is MISSING
    )


def test_required_fields_are_pinned() -> None:
    """``REQUIRED`` names every program cfg class with a field the task must state, and
    exactly those fields: a newly required field, or one that gains a default, fails here."""
    found = {
        cls: _no_default_fields(cls) for cls in _program_cfg_classes() if _no_default_fields(cls)
    }
    assert found == REQUIRED


@pytest.mark.parametrize(
    ("cls", "field"),
    [(cls, field) for cls, names in REQUIRED.items() for field in names],
    ids=[f"{_cfg_id(cls)}.{field}" for cls, names in REQUIRED.items() for field in names],
)
def test_required_field_fails_at_construction(cls: type, field: str) -> None:
    """Omitted, the field fails in the dataclass ``__init__``; stated as None, in the type check
    (a ``REQUIRED_NULLABLE`` field builds)."""
    rest = {name: value for name, value in VALID[cls].items() if name != field}
    with pytest.raises(TypeError, match=rf"missing 1 required keyword-only argument: '{field}'"):
        cls(**rest)
    if field in REQUIRED_NULLABLE.get(cls, ()):
        cls(**rest, **{field: None})
        return
    with pytest.raises(TypeError, match=rf"{cls.__name__}\.{field}: expected .*got NoneType None"):
        cls(**rest, **{field: None})


@pytest.mark.parametrize(
    ("cls", "changes", "exc", "match"), [row[1:] for row in ROWS], ids=[row[0] for row in ROWS]
)
def test_moved_check_fails_at_construction(
    cls: type, changes: dict[str, ConfigValue], exc: type[Exception], match: str
) -> None:
    with pytest.raises(exc, match=match):
        cls(**{**VALID[cls], **changes})


@pytest.mark.parametrize("task_id", list_tasks())
def test_a_nonzero_observation_annealing_fails_validation(task_id: str) -> None:
    """Every registered task states the range at (0, 0), and the pre-record check refuses
    another value, naming its key."""
    cfg = resolve_presets(gym.spec(task_id).kwargs["env_cfg_entry_point"]())
    group, param = OBSERVATION_ANNEALING
    table = cfg.adr_custom_cfg_dict
    assert tuple(table[group][param]) == (0.0, 0.0)
    # a new table, never an edit of the one the task's module may share
    cfg.adr_custom_cfg_dict = {**table, group: {**table[group], param: (0.0, 0.5)}}
    with pytest.raises(ValueError, match=r"observation_annealing\.coefficient is \(0\.0, 0\.5\)"):
        validate_program_cfg(cfg)


@pytest.mark.parametrize("task_id", list_tasks())
def test_a_missing_observation_annealing_fails_validation(task_id: str) -> None:
    """Omitting the range is refused as a nonzero one is, naming its key."""
    cfg = resolve_presets(gym.spec(task_id).kwargs["env_cfg_entry_point"]())
    group, param = OBSERVATION_ANNEALING
    table = cfg.adr_custom_cfg_dict
    cfg.adr_custom_cfg_dict = {
        **table,
        group: {k: v for k, v in table[group].items() if k != param},
    }
    with pytest.raises(ValueError, match=r"observation_annealing\.coefficient is missing"):
        validate_program_cfg(cfg)


@pytest.mark.parametrize("task_id", list_tasks())
def test_a_task_without_an_observation_table_fails_validation(task_id: str) -> None:
    """``obs_layouts()`` declares the channels; a task cfg that does not state it fails
    before the env is built, not first at a checkpoint check."""
    task_cls = type(gym.spec(task_id).kwargs["env_cfg_entry_point"]())
    no_table = type("NoTableCfg", (task_cls,), {"obs_layouts": ProgramEnvCfg.obs_layouts})
    with pytest.raises(ValueError, match="NoTableCfg declares no obs_layouts"):
        validate_program_cfg(resolve_presets(no_table()))
