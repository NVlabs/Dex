"""Deploy plan: the standard robot's deployment plan, generated from the task.

``standard_robot_plan(task)`` returns the ``policy`` / ``fabric`` / ``sim`` plan every
standard-robot student declares: the policy process reads the robot's sensors and the fabric
readback and emits the network inputs and the fabric targets; the fabric process integrates
the targets (the policy's, or the operator's cortex sources the plan keeps) against frozen
curriculum gains and the cell's declared world nominals; the sim process is the complement. Port names are the
contract's (``contract.PORT`` / ``PROCESS`` / ``SOURCE``), so the deployed artifact's topic
names have one home. The plan's nominals are derived here from the task's profile and fabric
world: the ready targets the fabric drives to when it comes up alone (mid-range of the action
layout's limits until the true ready pose is authored), the arm home pose and the table pose
with zero randomization.
``robot_fabric_process`` and ``robot_sim_complement`` are the plan's fabric and sim processes
alone, for a task that declares its own policy process.
``deployment_build(cfg)`` is the process membership a deploy host selects: the
``cfg.deploy_build`` every host assigns before it calls ``build_program(env)``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import numpy as np

from dextrah.nodes.scene.table import nominal_table_transform
from dextrah.program.contract import PORT, PROCESS, SOURCE, arm_output, arm_port
from dextrah.program.deploy import ComplementProcess, Frozen, Process, Sourced
from dextrah.robots.base import create_action_layout
from dextrah.robots.cell import active_arm

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from dex_tensors.engine import DeployBuild, ExternalInput, Ref

    from dextrah.envs.program_env_cfg import ProgramEnvCfg
    from dextrah.nodes.fabric import FabricNode, FabricTargetsNode
    from dextrah.nodes.kinematics import (
        ConstantsNode,
        FKNominalNode,
        FKRuntimeNode,
        PalmPoseNode,
    )
    from dextrah.nodes.scene.articulation import ArticulationSourceNode
    from dextrah.nodes.scene.table import TableSourceNode
    from dextrah.robots.base import RobotProfile

    from .nodes.actions import (
        LastActionsNode,
        PoseActionTargetsNode,
        RelativeActionTargetsNode,
    )
    from .nodes.adr import ADRValueProviderNode
    from .nodes.randomization import NoiseNode
    from .nodes.success import TerminationAggregatorNode
    from .observations.robot_state import NominalDeltaNode
    from .success_chain import SuccessChain
    from .vision import Vision


class RobotFabricTask(Protocol):
    """What the standard robot's ``fabric`` process and ``sim`` complement read: the task's
    profile and fabric world, the home external and the node handles of the fabric chain and
    the sim sources it freezes. A task with its own ``policy`` process exposes only these."""

    profile: RobotProfile
    world_yaml_name: str
    home_target: ExternalInput
    noise_q: NoiseNode
    adr: ADRValueProviderNode
    # control
    action_mapping: PoseActionTargetsNode | RelativeActionTargetsNode
    fabric: FabricNode
    fabric_targets: FabricTargetsNode
    palm_pose: PalmPoseNode
    # scene sources the fabric process freezes
    table: TableSourceNode
    articulation: ArticulationSourceNode
    # the sim complement's driver-facing outputs
    terminations: TerminationAggregatorNode
    success: SuccessChain


class StandardRobotTask(RobotFabricTask, Protocol):
    """What the standard robot exposes to the plan: the fabric task's handles plus the policy
    external and the node handles of the robot-side sensing chain the policy process reads."""

    policy_actions: ExternalInput
    # sensing
    noise_qd: NoiseNode
    fk_nominal: FKNominalNode
    fk_noisy: FKRuntimeNode
    nominal_delta_noisy: NominalDeltaNode
    constants: ConstantsNode
    # vision: the rig's raw frames and policy images, keyed by their port names
    # (``PORT.IMG_*_RAW`` / ``PORT.IMG_*``) in the policy's image order
    raw_images: Mapping[str, Ref]
    images: Mapping[str, Ref]
    vision: Vision
    # control
    last_actions: LastActionsNode


def ready_targets(profile: RobotProfile) -> dict[str, list[list[float]]]:
    """Bring-up-alone defaults for the fabric's target ports (plain lists — the plan
    artifact stays picklable): the mid-range of the action layout's arm and hand limits, a
    safe hold-ish configuration until the true ready pose (nominal FK + hand PCA coordinates)
    is authored.

    A pose-mode profile has its ready pose authored: the home palm pose and the home hand joints.

    Raises:
        ValueError: the profile is in pose mode and declares no home palm pose.
    """
    if profile.cfg.action_mode == "pose":
        if profile.cfg.home_palm_pose is None:
            raise ValueError(
                f"profile {profile.cfg.name!r}: pose mode needs a home_palm_pose for the fabric's ready targets"
            )
        hand_joints = profile.get_arm_config(active_arm(profile.cfg)).hand_joint_slice
        return {
            "arm": [list(map(float, profile.cfg.home_palm_pose))],
            "hand": [list(map(float, profile.cfg.home_position[hand_joints]))],
        }
    arm = create_action_layout(profile).arm_layouts[0]

    def mid(lim: tuple[Sequence[float], Sequence[float]]) -> list[list[float]]:
        lower = np.asarray(lim[0], dtype=np.float32)
        upper = np.asarray(lim[1], dtype=np.float32)
        return ((lower + upper) / 2)[None].tolist()

    return {"arm": mid(arm.arm_limits), "hand": mid(arm.hand_limits)}


def arm_home_nominal(profile: RobotProfile) -> list[list[float]]:
    """The active arm's slice of the profile's home pose, one row: the ``home_target``
    nominal."""
    arm_joints = profile.get_arm_config(active_arm(profile.cfg)).arm_joint_slice
    return [list(map(float, profile.cfg.home_position[arm_joints]))]


def standard_robot_plan(task: StandardRobotTask) -> list[Process | ComplementProcess]:
    """The standard robot's ``policy`` / ``fabric`` / ``sim`` deployment plan.

    Args:
        task: the task under construction, read inside its build block (the plan
            captures node refs, which only exist there), exposing the
            ``StandardRobotTask`` attributes.
    """
    fabric = robot_fabric_process(task)
    arm = active_arm(task.profile.cfg)
    return [
        Process(
            PROCESS.POLICY,
            camera_records=task.vision.camera_records,
            camera_pairs=task.vision.camera_pairs,
            inputs=robot_policy_inputs(task),
            # the network reads the fabric readback as its ``fabric_q`` channel
            observed=(PORT.FABRIC_Q,),
            outputs={
                # the student network's inputs (driver-side reads)
                **task.images,
                arm_port(arm, "fk_pos_noisy"): arm_output(task.fk_noisy, arm, "pos"),
                PORT.NOMINAL_DELTA_NOISY: task.nominal_delta_noisy.out,
                PORT.LAST_ACTIONS: task.last_actions.last_actions,
                # to the fabric process
                PORT.ARM_TARGET: task.action_mapping.arm_target,
                PORT.HAND_TARGET: task.action_mapping.hand_target,
            },
        ),
        fabric,
        robot_sim_complement(task),
    ]


def robot_policy_inputs(task: StandardRobotTask) -> dict[str, object]:
    """The standard robot's ``policy`` process inputs: its sensors and cameras, the frozen
    nominals and goal, the fabric position readback and the network's actions."""
    arm = active_arm(task.profile.cfg)
    return {
        # device: the robot's sensors (sim models these)
        PORT.Q: task.noise_q.out,
        PORT.QD: task.noise_qd.out,
        **task.raw_images,
        # per-run constants (tiled identical rows): snapshot
        PORT.NOMINAL_Q: Frozen(arm_output(task.constants, arm, "nominal_joint_pos")),
        PORT.NOMINAL_FK: Frozen(arm_output(task.fk_nominal, arm, "nominal_pos")),
        # trained constant fed straight to the network (a policy observation, no
        # wiring consumer): snapshot
        PORT.OBJECT_GOAL: Frozen(task.constants.object_goal),
        # readback transport from the fabric process
        PORT.FABRIC_Q: task.fabric.fabric_q,
        # the policy network output (driver-side)
        PORT.POLICY_ACTIONS: task.policy_actions,
    }


def robot_fabric_process(task: RobotFabricTask) -> Process:
    """The standard robot's ``fabric`` process: the policy-or-cortex target mux with the
    ready defaults, the frozen curriculum gains and the cell's declared world nominals.
    """
    profile = task.profile
    ready = ready_targets(profile)
    robot_base_z = float(profile.cfg.robot_base_pos[2])
    adr = task.adr
    return Process(
        PROCESS.FABRIC,
        inputs={
            # multi-source target ports (the mux, declared): the policy's wired outputs
            # OR the operator's cortex topics, selected by runtime mode. The robot process
            # boots the policy; ``initial`` is the source a mode
            # that does not name the port leaves it on. The defaults let the fabric come up
            # ALONE, driving to the ready configuration.
            PORT.ARM_TARGET: Sourced(
                sources={
                    SOURCE.POLICY: task.action_mapping.arm_target,
                    SOURCE.CORTEX: SOURCE.CORTEX_ARM_TARGET,
                },
                initial=SOURCE.CORTEX,
                default=ready["arm"],
            ),
            PORT.HAND_TARGET: Sourced(
                sources={
                    SOURCE.POLICY: task.action_mapping.hand_target,
                    SOURCE.CORTEX: SOURCE.CORTEX_HAND_TARGET,
                },
                initial=SOURCE.CORTEX,
                default=ready["hand"],
            ),
            # frozen curriculum values: trained-against snapshots
            PORT.DAMPING: Frozen(adr.fabric_params_damping_gain),
            PORT.ARM_SPEED_SCALE: Frozen(adr.fabric_params_arm_speed_scale),
            PORT.HAND_SPEED_SCALE: Frozen(adr.fabric_params_hand_speed_scale),
            PORT.VEL_FACTOR: Frozen(adr.pd_targets_velocity_target_factor),
            PORT.Q_SEED: task.noise_q.out,
            # whole-robot return-to-ready (untwist): the arm's cspace attractor target,
            # pinned to the profile HOME pose via the plan nominal (a machine fact, like
            # the table). The 'home' runtime mode toggles the fabric's attractors to
            # cspace_pos; hand ready rides the existing cortex hand source/defaults.
            PORT.HOME_TARGET: Frozen(task.home_target, nominal=arm_home_nominal(profile)),
            # world facts: DECLARED nominals — machine facts of the cell, versioned with
            # the plan (deploy config may override for calibration), never snapshotted
            # from a random training draw. Table nominal = the world-YAML pose the table
            # node perturbs around (zero-randomization pose); origins = one robot at zero.
            PORT.TABLE_TRANSFORMS: Frozen(
                task.table.table_transforms,
                nominal=nominal_table_transform(task.world_yaml_name, robot_base_z),
            ),
            PORT.ENV_ORIGINS: Frozen(task.articulation.env_origins, nominal=[[0.0, 0.0, 0.0]]),
        },
        outputs={
            PORT.JOINT_POS_TARGET: task.fabric_targets.joint_pos_target,
            PORT.JOINT_VEL_TARGET: task.fabric_targets.joint_vel_target,
            PORT.FABRIC_Q: task.fabric.fabric_q,
            PORT.FABRIC_QD: task.fabric.fabric_qd,
            PORT.FABRIC_QDD: task.fabric.fabric_qdd,
            # cortex task-space feedback (measured palm pos ++ commanded ori from the
            # selected target)
            PORT.PALM_POSE: task.palm_pose.palm_pose,
        },
    )


def robot_sim_complement(task: RobotFabricTask) -> ComplementProcess:
    """The standard robot's ``sim`` complement with its driver-facing termination outputs."""
    # The SIM process: EVERYTHING ELSE — the training env minus the declared robot
    # regions (ground, lighting, wrench, rewards, terminations, teacher channels: nothing
    # to remember to list). Ports derive from the robot declarations, keyed by ref key:
    # sim outputs = robot inputs produced sim-side; sim inputs = all robot outputs (incl.
    # the entry-consumed joint targets). Deploys WITH Isaac; env.step is the tick.
    return ComplementProcess(
        PROCESS.SIM,
        extra_outputs={
            PORT.TERMINATED: task.terminations.terminated,
            PORT.TRUNCATED: task.terminations.truncated,
            PORT.SUCCESS: task.success.success_trunc.success_truncated,
        },
    )


def deployment_build(cfg: ProgramEnvCfg) -> DeployBuild | None:
    """The process a deploy host builds, or ``None`` for training. ``deploy_build`` is a
    runtime field (``RUNTIME_FIELDS``) only a deploy host writes, so training cfgs lack it."""
    return getattr(cfg, "deploy_build", None)
