"""The Kuka-Allegro cell: the robot, its FK bodies and its three Realsenses, from today's constants.

The camera map is keyed by physical camera: ``left`` and ``right`` are the stereo pair the
lift and FMB students read (``KA_STEREO_CAMERAS`` in ``envs/kuka_allegro/common.py``);
no task reads ``center``. The right Realsense is mounted upside down; its ``"rotate180"``
flip is that camera stream's ``CameraStreamCfg.flip``, not a cell field (see
``dextrah.robots.cell``).
"""

from dextrah.assets.kuka_allegro.kuka_allegro import KUKA_ALLEGRO_CFG
from dextrah.robots.cell import (
    ContactRigCfg,
    FixedBaseCfg,
    FixedCameraCfg,
    HandPcaCfg,
    HandRigCfg,
    RobotCellCfg,
    TableWorldCfg,
)
from dextrah.robots.kuka_allegro import camera_calibration as calibration
from dextrah.robots.kuka_allegro import constants
from dextrah.robots.kuka_allegro.profile import KUKA_ALLEGRO_PROFILE_CFG
from dextrah.sensors.camera import PinholeLens


def _realsense(robot_T_cam: tuple[float, ...]) -> FixedCameraCfg:
    """One fixed Realsense of the rig: calibrated pose, the pinhole path (no measured K)."""
    return FixedCameraCfg(
        robot_T_cam=robot_T_cam,
        focal_length_mm=calibration.FOCAL_LENGTH_MM,
        horizontal_aperture_mm=calibration.HORIZONTAL_APERTURE_MM,
        intrinsic_matrix=None,
        intrinsics_source_resolution=None,
        lens=PinholeLens(),
    )


KUKA_ALLEGRO_CELL = RobotCellCfg(
    profile_cfg=KUKA_ALLEGRO_PROFILE_CFG,
    robot_cfg=KUKA_ALLEGRO_CFG,
    base=FixedBaseCfg(),
    hands={
        "primary": HandRigCfg(
            # The palm leads the primary FK bodies; the fingertips follow.
            palm_body=constants.FK_BODY_NAMES["primary"][0],
            idle_q=tuple(constants.CURLED_Q),
            postures={name: tuple(q) for name, q in constants.HAND_POSTURE_Q.items()},
            pca=HandPcaCfg(
                eigenvectors=constants.HAND_PCA_EIGENVECTORS,
                offset=constants.HAND_PCA_OFFSET,
                limits=(constants.HAND_PCA_MINS, constants.HAND_PCA_MAXS),
            ),
            contacts=ContactRigCfg(
                bodies=constants.KA_FINGER_BODIES,
                order=constants.KA_CONTACT_FINGER_ORDER,
            ),
            tactile=None,
            fk_point_offsets=(),
        ),
    },
    cameras={
        "left": _realsense(calibration.LEFT_CAMERA_TF),
        "center": _realsense(calibration.CENTER_CAMERA_TF),
        "right": _realsense(calibration.RIGHT_CAMERA_TF),
    },
    # Fabric collision geometry, scene table and visual-DR shader targets for this cell.
    world=TableWorldCfg(
        world_yaml_name="kuka_allegro_boxes",
        table_usd="table.usd",
        robot_shader_subpaths=(
            "Looks/arm_gray/Shader",
            "Looks/arm_orange/Shader",
            "Looks/allegro_black/Shader",
            "Looks/allegro_biotac/Shader",
        ),
        table_shader_subpath="table/Looks/OmniPBR/Shader",
    ),
)
