"""Rizon4s-Sharpa robot cell, using the existing robot and rig calibration sources.

Kit-free: the asset module supplying ``RIZON4S_SHARPA_CFG`` imports its configuration
types through ``dextrah.compat.isaaclab_cfg``, so deployments without Isaac Lab load it.
"""

from dextrah.assets.rizon_sharpa.rizon_sharpa import RIZON4S_SHARPA_CFG
from dextrah.robots.cell import (
    ContactRigCfg,
    FixedBaseCfg,
    FixedCameraCfg,
    HandPcaCfg,
    HandRigCfg,
    MountedCameraCfg,
    RobotCellCfg,
    TableWorldCfg,
    TactileRigCfg,
)
from dextrah.robots.rizon_sharpa import camera_calibration as calibration
from dextrah.robots.rizon_sharpa import camera_intrinsics as intrinsics
from dextrah.robots.rizon_sharpa import constants
from dextrah.robots.rizon_sharpa.profile import RIZON_SHARPA_PROFILE_CFG
from dextrah.sensors.camera import OpenCvFisheyeLens, PinholeLens

_FIXED_CAMERA_TRANSFORMS = {
    "left": calibration.LEFT_CAMERA_TF,
    "center": calibration.CENTER_CAMERA_TF,
}

RIZON_SHARPA_CELL = RobotCellCfg(
    profile_cfg=RIZON_SHARPA_PROFILE_CFG,
    robot_cfg=RIZON4S_SHARPA_CFG,
    base=FixedBaseCfg(),
    hands={
        "primary": HandRigCfg(
            palm_body=constants.PALM_FK_BODY_NAME,
            idle_q=tuple(constants.CURLED_Q),
            postures={},
            pca=HandPcaCfg(
                eigenvectors=constants.HAND_PCA_EIGENVECTORS,
                offset=constants.HAND_PCA_OFFSET,
                # Grasp-synergy coefficient limits: 22 residual offsets + the
                # open->close principal coefficient (see constants.py).
                limits=(constants.HAND_PCA_MINS, constants.HAND_PCA_MAXS),
            ),
            contacts=ContactRigCfg(
                bodies=constants.RIZON_FINGER_BODIES,
                order=constants.RIZON_FINGER_ORDER,
            ),
            tactile=TactileRigCfg(
                finger_bodies={
                    "thumb": "right_thumb_elastomer",
                    "index": "right_index_elastomer",
                    "middle": "right_middle_elastomer",
                    "ring": "right_ring_elastomer",
                    "pinky": "right_pinky_elastomer",
                },
                finger_order=("thumb", "index", "middle", "ring", "pinky"),
                # robot-control's SharpaDriver channel order (its SHM finger_names too)
                driver_finger_order=("pinky", "ring", "middle", "index", "thumb"),
                anchor_link_names=(
                    "right_thumb_fingertip",
                    "right_index_fingertip",
                    "right_middle_fingertip",
                    "right_ring_fingertip",
                    "right_pinky_fingertip",
                ),
                blur=True,
                max_distance=0.015,
                cpd_max_dist=0.5,
                correction_scale=1e-3,
                pts_offsets=0.0,
                offset_pos=(0.0, 0.0, 0.0),
                offset_rot_xyzw=(0.0, 0.0, 0.0, 1.0),
                pattern_resolution=0.01,
                pattern_size=(0.5, 0.5),
            ),
            fk_point_offsets=(),
        ),
    },
    cameras={
        **{
            name: FixedCameraCfg(
                robot_T_cam=_FIXED_CAMERA_TRANSFORMS[name],
                focal_length_mm=calibration.FOCAL_LENGTH_MM,
                horizontal_aperture_mm=calibration.HORIZONTAL_APERTURE_MM,
                intrinsic_matrix=intrinsics.RIZON_FMB_INTRINSIC_MATRICES[stream],
                intrinsics_source_resolution=intrinsics.RIZON_FMB_INTRINSICS_SOURCE_RESOLUTION,
                lens=PinholeLens(),
            )
            for stream, name in intrinsics.RIZON_FMB_INTRINSICS_PHYSICAL_EYES.items()
        },
        "basler_center": FixedCameraCfg(
            robot_T_cam=calibration.BASLER_CENTER_ROBOT_T_CAMERA,
            focal_length_mm=calibration.FOCAL_LENGTH_MM,
            horizontal_aperture_mm=calibration.HORIZONTAL_APERTURE_MM,
            intrinsic_matrix=calibration.BASLER_CENTER_INTRINSIC_MATRIX,
            intrinsics_source_resolution=calibration.BASLER_CENTER_SOURCE_RESOLUTION,
            lens=OpenCvFisheyeLens(
                calibration.BASLER_CENTER_DISTORTION_COEFFICIENTS,
                calibration.BASLER_CENTER_MAX_FOV_DEG,
            ),
        ),
        "wrist": MountedCameraCfg(
            parent_body=calibration.WRIST_CAMERA_LINK,
            parent_T_cam=calibration.WRIST_CAMERA_OPTICAL_T_CAM,
            focal_length_mm=calibration.FOCAL_LENGTH_MM,
            horizontal_aperture_mm=calibration.HORIZONTAL_APERTURE_MM,
            intrinsic_matrix=intrinsics.RIZON_WRIST_INTRINSIC_MATRICES["wrist"],
            intrinsics_source_resolution=intrinsics.RIZON_WRIST_INTRINSICS_SOURCE_RESOLUTION,
            lens=PinholeLens(),
        ),
    },
    # Fabric collision geometry, scene table and visual-DR shader targets for this cell.
    world=TableWorldCfg(
        world_yaml_name="rizon4s_sharpa_boxes",
        table_usd="rizon_sharpa_table.usda",
        robot_shader_subpaths=(
            "Looks/SharpaArtist/Shader",
            "Looks/SharpaShell/Shader",
            "Looks/SharpaPad/Shader",
            "Looks/Rizon4sArtist/Shader",
        ),
        table_shader_subpath="table/Looks/OmniPBR/Shader",
    ),
)
