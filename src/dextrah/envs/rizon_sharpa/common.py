"""Rizon4s-Sharpa program parts more than one task uses: the cell's fixed camera records, the
320x240 stereo rig the FMB and peg-lift students render, the robot's reset-mode physics DR
terms.
"""

from __future__ import annotations

from dextrah.assets.tree_paths import (
    DISTILLATION_TEXTURES_TREE,
    FABRICS_OBJECTS_TREE,
    RIZON_SHARPA_TACTILE_TREE,
    SCENE_OBJECTS_TREE,
)
from dextrah.assets.trees import TreeUse
from dextrah.compat.isaaclab_cfg import mdp
from dextrah.envs.program_env_cfg import OBJECT_ASSET, ROBOT_ASSET, PhysicsDRCfg
from dextrah.nodes.camera_rig import (
    CameraStreamCfg,
    CameraStreamParentCfg,
    DepthCameraMaskCfg,
    RobotBaseCameraParentCfg,
)
from dextrah.robots.rizon_sharpa.camera_calibration import IMAGE_HEIGHT, IMAGE_WIDTH
from dextrah.robots.rizon_sharpa.profile import RIZON_SHARPA_PROFILE_CFG

# The cell's fixed eyes as the lift students render them; a rig maps stream names to records.
# Each record names its cell camera (pose and measured K from the cell) and carries its own
# render choices. The fixed eyes render RGB at
# 160x120, upright, the rig's background-mask depth threshold (1.9 m) inside the 2 m far clip.
# The left eye sits in the robot base frame and jitters 3 deg / 0.03 m there. Every record
# reads its frames at their render step: no observation delay (``dextrah.nodes.delay``) until a task's
# goal widens it, and the records derived from them inherit that.
RS_LEFT_CAMERA = CameraStreamCfg(
    camera="left",
    fabric_obstacle=True,
    parent=RobotBaseCameraParentCfg(),
    pair_with=None,
    img_width=IMAGE_WIDTH,
    img_height=IMAGE_HEIGHT,
    data_types=("rgb",),
    flip="none",
    depth_clip_far=2.0,
    mask=DepthCameraMaskCfg(threshold_m=1.9),
    rand_rot_range_deg=3.0,
    rand_pos_range_m=0.03,
    mount_jitter="parent_euler",
    delay_steps=(0, 0),
    delay_fraction=(0.0, 0.0),
    pair_skew_fraction=(0.0, 0.0),
)
# The center eye fixed on the left one (the stream "left") at the cell's camera-in-camera
# calibration, jittering 2 deg / 0.003 m on top of it in the left eye's frame (the stereo
# student's right eye).
RS_RIGHT_ON_LEFT_CAMERA = RS_LEFT_CAMERA.replace(
    camera="center",
    parent=CameraStreamParentCfg(stream="left"),
    pair_with="left",
    rand_rot_range_deg=2.0,
    rand_pos_range_m=0.003,
)

# FMB and peg-lift students use 320x240 images with 0.5 deg / 5 mm left-eye jitter.
# Everything else is the lift rig's: the cameras, the center eye on the left one with its
# 2 deg / 3 mm jitter in the left eye's frame, the flips, the mask depth and the far clip.
RS_STEREO_320X240_CAMERAS = {
    "left": RS_LEFT_CAMERA.replace(
        img_width=320, img_height=240, rand_rot_range_deg=0.5, rand_pos_range_m=0.005
    ),
    "right": RS_RIGHT_ON_LEFT_CAMERA.replace(img_width=320, img_height=240),
}

# fabrics-sim's robot tree and world primitives: the simulator spawns the articulation from the
# robot tree, and the fabric and the profile's kinematics read both in the simulator and on the
# deployed robot alike. Every Rizon-Sharpa task reads them.
RS_ROBOT_TREES: dict[str, TreeUse] = {
    RIZON_SHARPA_PROFILE_CFG.asset_tree: TreeUse(robot=True),
    FABRICS_OBJECTS_TREE: TreeUse(robot=True),
}

# The simulated tactile sensor reads its maps from this tree; the robot streams tactile images
# and reads no map, so it is simulator-only.
RS_TACTILE_TREES: dict[str, TreeUse] = {RIZON_SHARPA_TACTILE_TREE: TreeUse(robot=False)}

# Insertion tables and Newton Warp object textures; each task adds the tree its objects and
# fixtures sit in, except the plug/socket task, which lists its own trees.
RS_INSERTION_TREES: dict[str, TreeUse] = {
    **RS_ROBOT_TREES,
    SCENE_OBJECTS_TREE: TreeUse(robot=False),
    DISTILLATION_TEXTURES_TREE: TreeUse(robot=False),
}

# The reset-mode event terms at their initial ranges
# (physics_adr_initial_ranges); each task's physics_adr_ranges widens them.
RS_PHYSICS_DR: dict[str, PhysicsDRCfg] = {
    "robot_physics_material": PhysicsDRCfg(
        func=mdp.randomize_rigid_body_material,
        asset=ROBOT_ASSET,
        body_names=".*",
        params={
            "static_friction_range": (1.0, 1.0),
            "dynamic_friction_range": (1.0, 1.0),
            "restitution_range": (1.0, 1.0),
            "num_buckets": 250,
        },
    ),
    "robot_joint_stiffness_and_damping": PhysicsDRCfg(
        func=mdp.randomize_actuator_gains,
        asset=ROBOT_ASSET,
        joint_names=".*",
        params={
            "stiffness_distribution_params": (1.0, 1.0),
            "damping_distribution_params": (1.0, 1.0),
            "operation": "scale",
            "distribution": "uniform",
        },
    ),
    "robot_joint_friction": PhysicsDRCfg(
        func=mdp.randomize_joint_parameters,
        asset=ROBOT_ASSET,
        joint_names=".*",
        params={
            "friction_distribution_params": (0.0, 0.0),
            "operation": "scale",
            "distribution": "uniform",
        },
    ),
    "robot_joint_armature": PhysicsDRCfg(
        func=mdp.randomize_joint_parameters,
        asset=ROBOT_ASSET,
        joint_names=".*",
        params={
            "armature_distribution_params": (0.01, 0.01),
            "operation": "scale",
            "distribution": "uniform",
        },
    ),
    "object_physics_material": PhysicsDRCfg(
        func=mdp.randomize_rigid_body_material,
        asset=OBJECT_ASSET,
        body_names=".*",
        params={
            "static_friction_range": (1.0, 1.0),
            "dynamic_friction_range": (1.0, 1.0),
            "restitution_range": (1.0, 1.0),
            "num_buckets": 250,
        },
    ),
    "object_scale_mass": PhysicsDRCfg(
        func=mdp.randomize_rigid_body_mass,
        asset=OBJECT_ASSET,
        params={
            "mass_distribution_params": (1.0, 1.0),
            "operation": "scale",
            "distribution": "uniform",
        },
    ),
}
