"""Kuka-Allegro program parts more than one task family uses: the robot's reset-mode physics
DR terms, which the lift, FMB insertion and cspace reposing tasks share, the stereo pair the
lift and FMB insertion students observe, and the store trees every Kuka-Allegro task
reads for its robot.
"""

from __future__ import annotations

from dextrah.assets.tree_paths import FABRICS_OBJECTS_TREE, KUKA_ALLEGRO_USD_TREE
from dextrah.assets.trees import TreeUse
from dextrah.compat.isaaclab_cfg import mdp
from dextrah.envs.program_env_cfg import OBJECT_ASSET, ROBOT_ASSET, PhysicsDRCfg
from dextrah.nodes.camera_rig import (
    CameraStreamCfg,
    CameraStreamParentCfg,
    DepthCameraMaskCfg,
    RobotBaseCameraParentCfg,
)
from dextrah.robots.kuka_allegro.camera_calibration import IMAGE_HEIGHT, IMAGE_WIDTH
from dextrah.robots.kuka_allegro.profile import KUKA_ALLEGRO_PROFILE_CFG

# The simulator spawns the articulation from kuka_allegro_usd's USDs, so that tree is
# simulator-only. The fabric and the profile's kinematics read fabrics-sim's robot tree and
# world primitives in the simulator and on the deployed robot alike.
KA_ROBOT_TREES: dict[str, TreeUse] = {
    KUKA_ALLEGRO_USD_TREE: TreeUse(robot=False),
    KUKA_ALLEGRO_PROFILE_CFG.asset_tree: TreeUse(robot=True),
    FABRICS_OBJECTS_TREE: TreeUse(robot=True),
}

# The reset-mode event terms at their initial ranges; each task's physics_adr_ranges widens them.
KA_PHYSICS_DR: dict[str, PhysicsDRCfg] = {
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

# The robot's vetted stereo pair: the cell's left Realsense in the robot base frame and the
# right one (mounted upside down) fixed on it at the cell's camera-in-camera calibration,
# rendered at the calibration module's size; RGB, with background masks (1.9 m) inside the
# 2 m far clip. The left eye jitters 3 deg / 0.03 m in the base frame, the right eye
# 2 deg / 0.003 m on top of it in the left eye's frame. Frames are read at their render
# step: no observation delay (``dextrah.nodes.delay``) until a task's goal widens it.
KA_STEREO_CAMERAS: dict[str, CameraStreamCfg] = {
    "left": CameraStreamCfg(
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
    ),
    "right": CameraStreamCfg(
        camera="right",
        fabric_obstacle=True,
        parent=CameraStreamParentCfg(stream="left"),
        pair_with="left",
        img_width=IMAGE_WIDTH,
        img_height=IMAGE_HEIGHT,
        data_types=("rgb",),
        flip="rotate180",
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
