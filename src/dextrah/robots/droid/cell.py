"""The Droid FR3 cell: the robot, its parallel gripper, its two RealSenses and the bench table.

The gripper has no synergy basis (``pca=None``): pose mode commands its one joint directly.
Its two inner-finger FK points sit on the TCP plane, moved along the gripper axis from the
finger links' origins (``fk_point_offsets``).

The cameras are keyed by physical camera: `left` and `right` are the student stereo pair.
Both render the fx pinhole, no measured K (camera_calibration).
"""

from dextrah.assets.droid.droid import DROID_FR3_CFG
from dextrah.robots.cell import (
    ContactRigCfg,
    FixedBaseCfg,
    FixedCameraCfg,
    FkPointOffsetCfg,
    HandRigCfg,
    RobotCellCfg,
    TableWorldCfg,
)
from dextrah.robots.droid import camera_calibration as calibration
from dextrah.robots.droid import constants
from dextrah.robots.droid.profile import DROID_FR3_PROFILE_CFG
from dextrah.sensors.camera import PinholeLens


def _realsense(robot_T_cam: tuple[float, ...], horizontal_aperture_mm: float) -> FixedCameraCfg:
    """One fixed RealSense of the rig: calibrated pose, the fx pinhole (no measured K)."""
    return FixedCameraCfg(
        robot_T_cam=robot_T_cam,
        focal_length_mm=calibration.FOCAL_LENGTH_MM,
        horizontal_aperture_mm=horizontal_aperture_mm,
        intrinsic_matrix=None,
        intrinsics_source_resolution=None,
        lens=PinholeLens(),
    )


# The two inner-finger FK points, moved in the gripper body's frame. Its +Z points back at the
# robot base, so the fingertip offset runs along -Z. The first FK point is the TCP itself.
_FINGER_TCP_BODY = "right_gripper"
_FINGER_TCP_OFFSET_M = (0.0, 0.0, -constants.FK_FINGER_POS_OFFSET)

# The stock Franka materials fabrics-sim's droid_appearance_delta grafts onto each arm link, the
# ones the visual randomization varies in gloss like the Kuka and Rizon materials. The spawn USD
# nests every link under its parent, so a link's path lists the whole chain above it.
_ARM_SHADER_MATERIALS = ("PlasticWhite", "PlasticGray", "PlasticBlack", "Aluminum", "AluminumRough")
_NUM_ARM_LINKS = 8


def _arm_shader_subpaths() -> tuple[str, ...]:
    """The grafted arm shaders, panda_link0 to panda_link7, under the robot prim."""
    chain = "Geometry/base_link"
    subpaths = []
    for index in range(_NUM_ARM_LINKS):
        chain = f"{chain}/panda_link{index}"
        subpaths.extend(
            f"{chain}/colored_visual/Looks/{material}/Shader" for material in _ARM_SHADER_MATERIALS
        )
    return tuple(subpaths)


# The gripper's one material, bound on robotiq_base_link for the whole Robotiq subtree.
_GRIPPER_SHADER_SUBPATH = "Looks/RobotiqBlack/Shader"

DROID_FR3_CELL = RobotCellCfg(
    profile_cfg=DROID_FR3_PROFILE_CFG,
    robot_cfg=DROID_FR3_CFG,
    base=FixedBaseCfg(),
    hands={
        "primary": HandRigCfg(
            # The TCP leads the primary FK bodies, the two inner fingers follow.
            palm_body=constants.FK_BODY_NAMES["primary"][0],
            idle_q=constants.GRIPPER_HOME_Q,
            postures={},
            # A parallel gripper has no synergy basis.
            pca=None,
            # The two inner fingers, left first: the grasp's contact fingers, in hand_forces order.
            contacts=ContactRigCfg(
                bodies={"left": "robotiq_left_inner_finger", "right": "robotiq_right_inner_finger"},
                order=("left", "right"),
            ),
            tactile=None,
            fk_point_offsets=tuple(
                FkPointOffsetCfg(finger, _FINGER_TCP_BODY, _FINGER_TCP_OFFSET_M)
                for finger in constants.FK_BODY_NAMES["primary"][1:]
            ),
        ),
    },
    # The students' stereo pair at its calibrated poses.
    cameras={
        "left": _realsense(calibration.LEFT_CAMERA_TF, calibration.STEREO_HORIZONTAL_APERTURE_MM),
        # The left camera's aperture: both stereo eyes render with it (camera_calibration).
        "right": _realsense(calibration.RIGHT_CAMERA_TF, calibration.STEREO_HORIZONTAL_APERTURE_MM),
    },
    # The 1.2 m bench: its fabric world and the large table, which nests its material one level
    # down, under "geom".
    world=TableWorldCfg(
        world_yaml_name=constants.FABRIC_WORLD_NAME,
        table_usd="droid_table_large.usda",
        # The grafted arm materials and the gripper's: the students' visual randomization
        # varies their gloss per env, as it does for the Kuka and Rizon materials.
        robot_shader_subpaths=(*_arm_shader_subpaths(), _GRIPPER_SHADER_SUBPATH),
        table_shader_subpath="table/geom/Looks/OmniPBR/Shader",
    ),
)
