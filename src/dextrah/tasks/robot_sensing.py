"""Robot sensing: joint noise, object state and its noise, FK, nominal FK,
proprioception, nominal deltas and the task observations — the sim side of the
deployment boundary and the deployable chain that reads it.

Registers (in order): ``noise_q``, ``noise_qd``, ``object_state``, ``noise_op``,
``noise_orot_axis`` (the ``so3`` noise mode only), ``noise_orot``, ``fk_clean``,
``fk_noisy``, ``fk_palm``, ``fk_nominal``, ``proprio_clean``, ``nominal_delta_noisy``,
``nominal_delta_clean``, ``task_obs_noisy``, ``task_obs_clean``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from dextrah.nodes.kinematics import FKNominalNodeCfg, FKRuntimeNodeCfg
from dextrah.program.contract import arm_output

from .nodes.randomization import NoiseNodeCfg, RandomAxisNodeCfg
from .nodes.success import ObjectStateNodeCfg
from .observations.robot_state import (
    NominalDeltaNodeCfg,
    ProprioceptionNodeCfg,
    TaskObsCleanNodeCfg,
    TaskObsNoisyNodeCfg,
)

if TYPE_CHECKING:
    from dextrah.nodes.kinematics import ConstantsNode
    from dextrah.robots.base import RobotProfile
    from dextrah.robots.cell import FkPointOffsetCfg

    from .curriculum import Curriculum
    from .robot_rig import SceneSources


def noise_graph_suffix(object_rot_noise_mode: str) -> str:
    """The graph-name suffix ``check_contract`` selects the node set by: ``_so3`` for the
    ``so3`` mode (``noise_orot_axis`` registers), none for ``additive``."""
    return "_so3" if object_rot_noise_mode == "so3" else ""


class RobotSensing:
    """Measurements and their noisy twins, clean and noisy FK and proprioception.

    The FK nodes compute every arm of the profile; proprioception and the nominal deltas
    read ``arm``'s outputs, and the blocks wired to this sensing read ``self.arm``.

    Args:
        scene: the program's scene (articulation and object source).
        curriculum: the curriculum (noise parameters, observation annealing).
        constants: the task's ConstantsNode (home and nominal joint positions).
        profile: the robot profile.
        arm: the index of the arm the task drives (``dextrah.robots.cell.active_arm``).
        robot_height: the robot base z the object state is expressed against.
        object_rot_noise_mode: the object orientation's ``NoiseNode`` mode —
            ``additive`` (every registered task) or ``so3``, whose per-episode bias axis
            ``noise_orot_axis`` holds. The joint and object-position noise is
            ``additive``, the one mode a vector has.
        fk_point_offsets: the active hand's ``HandRigCfg.fk_point_offsets``, which the
            runtime FK nodes here apply. The nominal FK keeps the body origins.
    """

    def __init__(
        self,
        *,
        scene: SceneSources,
        curriculum: Curriculum,
        constants: ConstantsNode,
        profile: RobotProfile,
        arm: int,
        robot_height: float,
        object_rot_noise_mode: str,
        fk_point_offsets: tuple[FkPointOffsetCfg, ...],
    ) -> None:
        self.arm = arm
        joint_slice = profile.get_arm_config(arm).joint_slice
        arm_joint_slice = (joint_slice.start, joint_slice.stop)
        articulation = scene.articulation
        noise_params = curriculum.noise_params
        self.noise_q = NoiseNodeCfg(mode="additive").make(
            signal=articulation.joint_pos,
            bias=noise_params.joint_pos_noise_bias,
            width=noise_params.joint_pos_noise_width,
        )
        self.noise_qd = NoiseNodeCfg(mode="additive").make(
            signal=articulation.joint_vel,
            bias=noise_params.joint_vel_noise_bias,
            width=noise_params.joint_vel_noise_width,
        )
        self.object_state = ObjectStateNodeCfg(robot_height=robot_height).make(
            object_root_pos=scene.obj.object_root_pos,
            object_root_quat=scene.obj.object_root_quat,
            object_root_vel=scene.obj.object_root_vel,
            env_origins=articulation.env_origins,
        )
        self.noise_op = NoiseNodeCfg(mode="additive").make(
            signal=self.object_state.object_pos,
            bias=noise_params.object_pos_noise_bias,
            width=noise_params.object_pos_noise_width,
        )
        bias_axis = None
        if object_rot_noise_mode == "so3":
            self.noise_orot_axis = RandomAxisNodeCfg().make()
            bias_axis = self.noise_orot_axis.axis
        self.noise_orot = NoiseNodeCfg(mode=object_rot_noise_mode).make(
            signal=self.object_state.object_rot,
            bias=noise_params.object_rot_noise_bias,
            width=noise_params.object_rot_noise_width,
            bias_axis=bias_axis,
        )
        self.fk_clean = FKRuntimeNodeCfg(
            include_all_bodies=True, point_offsets=fk_point_offsets
        ).make(joint_pos=articulation.joint_pos, joint_vel=articulation.joint_vel)
        self.fk_noisy = FKRuntimeNodeCfg(point_offsets=fk_point_offsets).make(
            joint_pos=self.noise_q.out, joint_vel=self.noise_qd.out
        )
        # cortex feedback: measured-q FK palm position (the palm pose node pairs it
        # with the commanded orientation)
        self.fk_palm = FKRuntimeNodeCfg(point_offsets=fk_point_offsets).make(
            joint_pos=self.noise_q.out
        )
        self.fk_nominal = FKNominalNodeCfg().make(home_joint_pos=constants.home_joint_pos)
        self.proprio_clean = ProprioceptionNodeCfg().make(
            joint_pos=articulation.joint_pos,
            joint_vel=articulation.joint_vel,
            arm_fk_pos=[arm_output(self.fk_clean, arm, "pos")],
            arm_fk_vel=[arm_output(self.fk_clean, arm, "vel")],
        )
        self.nominal_delta_noisy = NominalDeltaNodeCfg(arm_joint_slice=arm_joint_slice).make(
            joint_pos=self.noise_q.out,
            nominal_q=arm_output(constants, arm, "nominal_joint_pos"),
            fk_pos=arm_output(self.fk_noisy, arm, "pos"),
            nominal_fk=arm_output(self.fk_nominal, arm, "nominal_pos"),
        )
        self.nominal_delta_clean = NominalDeltaNodeCfg(arm_joint_slice=arm_joint_slice).make(
            joint_pos=articulation.joint_pos,
            nominal_q=arm_output(constants, arm, "nominal_joint_pos"),
            fk_pos=arm_output(self.fk_clean, arm, "pos"),
            nominal_fk=arm_output(self.fk_nominal, arm, "nominal_pos"),
        )
        self.task_obs_noisy = TaskObsNoisyNodeCfg().make(
            object_pos=self.noise_op.out, object_rot=self.noise_orot.out
        )
        self.task_obs_clean = TaskObsCleanNodeCfg().make(
            object_pos=self.object_state.object_pos,
            object_rot=self.object_state.object_rot,
            object_vel=self.object_state.object_vel,
        )
