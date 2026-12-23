"""The program stack's names, in one place, and typed handles over them.

``tasks/lift.py`` and ``tasks/insertion.py`` build the programs from the
shared ``task/`` parts;
this module spells every
name the built graphs expose — node names (``NODE``), deployment-plan port, process and
source names (``PORT``, ``PROCESS``, ``SOURCE``) and the ``get_rewards``
extras keys (``EXTRAS``) — so the tools that read a program (the env shell,
the play script, the viser streams, the checkpoint sidecar) never spell a
``"node.attr"`` string themselves. ``check_contract`` compares a built
graph's node set with the program's table; the handles wrap the lookups the
tools perform, with the same tolerance of absence each tool has today.

This module imports nothing from the builders it describes;
``tests/program/test_contract.py`` pins it against the built programs.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import TYPE_CHECKING

from dextrah.program.bases import ComputeNode, MonoImagePreproc
from dextrah.program.deploy import Process

if TYPE_CHECKING:
    import torch
    from dex_tensors.engine import Graph, Program, Ref

    from dextrah.nodes.fabric import FabricNode
    from dextrah.nodes.scene.adr_stepper import ADRStepperNode
    from dextrah.program.deploy import ComplementProcess


# The modes ``NoiseNodeCfg.mode`` and ``ProgramEnvCfg.object_rot_noise_mode`` name.
NOISE_MODES = ("additive", "so3")


def arm_port(arm: int, name: str) -> str:
    """The per-arm name ``arm_{arm}_{name}``: an FK or constants node's output (``arm_1_pos``,
    ``arm_1_nominal_joint_pos``) or a policy channel and its port (``arm_1_fk_pos_noisy``).
    The builders read and name their arm (``dextrah.robots.cell.active_arm``) through it."""
    return f"arm_{arm}_{name}"


def arm_output(node: ComputeNode, arm: int, name: str) -> Ref:
    """``node``'s per-arm output ``arm_port(arm, name)``, the ref a builder wires."""
    return getattr(node, arm_port(arm, name))


def camera_node(name: str) -> str:
    """Source node name for a declared camera stream."""
    return f"{name}_camera"


def delay_node(source: str) -> str:
    """Name of the observation-delay select serving the source node ``source`` (a camera timing
    group's first stream's node, or the TacMap block's). A task builds one, with its ring, only
    where it states a nonzero range, so no table lists either; ``check_contract`` admits both
    beside their source."""
    return f"{source}_delay"


def delay_ring_node(source: str) -> str:
    """Name of the observation-delay ring of the source node ``source`` (``delay_node``)."""
    return f"{source}_delay_ring"


def image_preproc_node(name: str) -> str:
    """Preprocessing node name for one RGB stream."""
    return f"{name}_image_preproc"


def raw_image_port(name: str) -> str:
    """Deployment port name of one RGB stream's raw frames."""
    return f"img_{name}_raw"


def image_port(name: str) -> str:
    """Port and policy channel name of one RGB stream's preprocessed image."""
    return f"img_{name}"


def depth_port(name: str) -> str:
    """Camera source output and policy channel name of one stream's depth image."""
    return f"depth_{name}"


def mask_port(name: str) -> str:
    """Camera source output and aux name of one stream's depth mask."""
    return f"mask_{name}"


def camera_stream(port: str) -> str | None:
    """The stream of a raw RGB port, or None for another kind of port."""
    if port.startswith("img_") and port.endswith("_raw") and len(port) > 8:
        return port[4:-4]
    return None


class NODE:
    """Node names assigned by the task program builders and the shared part constructors
    in ``task/``."""

    # a bare engine Tick registers under its class name
    TICK = "Tick"
    # scene and parameters
    ADR = "adr"
    ADR_STEPPER = "adr_stepper"
    ARTICULATION = "articulation"
    CONSTANTS = "constants"
    EPISODE = "episode"
    GROUND = "ground"
    LIGHTING = "lighting"
    OBJ = "obj"
    STATIC = "static"
    TABLE = "table"
    # noise
    NOISE_OP = "noise_op"
    NOISE_OROT = "noise_orot"
    # the so3 noise mode's per-episode bias axis (the ``<program>_so3`` graphs only)
    NOISE_OROT_AXIS = "noise_orot_axis"
    NOISE_PARAMS = "noise_params"
    NOISE_Q = "noise_q"
    NOISE_QD = "noise_qd"
    # kinematics and object state
    FK_CLEAN = "fk_clean"
    FK_NOISY = "fk_noisy"
    FK_NOMINAL = "fk_nominal"
    FK_PALM = "fk_palm"
    OBJECT_STATE = "object_state"
    PALM_POSE = "palm_pose"
    # observations
    HAND2OBJ_DIST = "hand2obj_dist"
    HAND2OBJECT_OBS = "hand2object_obs"
    NOMINAL_DELTA_CLEAN = "nominal_delta_clean"
    NOMINAL_DELTA_NOISY = "nominal_delta_noisy"
    OBJECT_GOAL_DISTANCE = "object_goal_distance"
    PROPRIO_CLEAN = "proprio_clean"
    TASK_OBS_CLEAN = "task_obs_clean"
    TASK_OBS_NOISY = "task_obs_noisy"
    # control
    ACTION_MAPPING = "action_mapping"
    FABRIC = "fabric"
    FABRIC_TARGETS = "fabric_targets"
    LAST_ACTIONS = "last_actions"
    WRENCH = "wrench"
    # reward, success, termination
    DWELL = "dwell"
    FINGER_CURL_PENALTY = "finger_curl_penalty"
    HAND_TO_OBJECT_REWARD = "hand_to_object_reward"
    IN_SUCCESS = "in_success"
    LIFT_REWARD = "lift_reward"
    OBJECT_TO_GOAL_REWARD = "object_to_goal_reward"
    OUT_OF_BOUNDS = "out_of_bounds"
    REWARD_AGG = "reward_agg"
    SUCCESS_METRIC = "success_metric"
    SUCCESS_TRUNC = "success_trunc"
    TERMINATIONS = "terminations"
    TRUE_OBJECTIVE = "true_objective"
    VISUAL_RANDOMIZATION = "visual_randomization"
    # insertion: the fixture, the annealed goal, keypoints, contacts and their observations
    SPAWN_OFFSETS = "spawn_offsets"
    BOARD = "board"
    ADR_FRACTION = "adr_fraction"
    GOAL = "goal"
    PEG_KEYPOINTS = "peg_keypoints"
    GOAL_KEYPOINTS = "goal_keypoints"
    GRASP_FRAME = "grasp_frame"
    CONTACT_PENALTY = "contact_penalty"
    RECEPTACLE_CONTACT_PENALTY = "receptacle_contact_penalty"
    CONTACT_FORCES = "contact_forces"
    POINTCLOUD = "pointcloud"
    BOARD_POSE = "board_pose"
    # contacts: built by insertion, looked up optionally by play and viser
    CONTACT_SENSORS = "contact_sensors"
    # tactile: looked up optionally by play and viser; built by insertion_distill_visuotactile
    SHARPA_TACTILE = "sharpa_tactile"
    # the insertion students: their aux labels, and the visuotactile student's anchors and maps
    OBJECT_ROT_6D = "object_rot_6d"
    PEG_KEYPOINTS_FLAT = "peg_keypoints_flat"
    PEG_TIGHT_KEYPOINTS = "peg_tight_keypoints"
    PEG_TIGHT_KEYPOINTS_FLAT = "peg_tight_keypoints_flat"
    FINGERTIP_CONTACT_BINARY = "fingertip_contact_binary"
    OBJECT_TARGET_CONTACT_BINARY = "object_target_contact_binary"
    TACTILE_ANCHOR_FK = "tactile_anchor_fk"
    TACTILE_ANCHOR = "tactile_anchor"
    TACTILE_PREPROC = "tactile_preproc"
    # ── reposing ── the object's keypoints and the optional blocks
    OBJECT_KEYPOINTS = "object_keypoints"
    GRAVITY_ANNEAL = "gravity_anneal"
    CONTACT_GATED_REWARD = "contact_gated_reward"
    FINGERTIP_FORCE_PENALTY = "fingertip_force_penalty"
    # the reposing students' peg labels: the aux box and its two flat views
    PEG_AUX_KEYPOINTS = "peg_aux_keypoints"
    PEG_AUX_KEYPOINTS_FLAT = "peg_aux_keypoints_flat"
    PEG_AUX_TOP2_CENTER_KEYPOINTS_FLAT = "peg_aux_top2_center_keypoints_flat"
    # the Droid lift: the finger contacts (the critic's hand forces), the grasp reward's support
    # height and the reward and penalty the parallel gripper adds. Its goal reward and contact
    # penalty keep the names OBJECT_TO_GOAL_REWARD and CONTACT_PENALTY
    CONTACTS = "contacts"
    OBJECT_SUPPORT_HEIGHT = "object_support_height"
    GRASP_REWARD = "grasp_reward"
    ACTION_RATE_PENALTY = "action_rate_penalty"
    # the clutter lift: every object's state for the teacher and critic, the count of
    # successes in a row its curriculum reads, and the diverged-world flag that ends an
    # episode (the skill graphs' name for it). Its goal keeps the name GOAL
    CLUTTER_STATE = "clutter_state"
    SUCCESS_STREAK = "success_streak"
    NON_FINITE_WORLD = "non_finite_world"
    # the foveated clutter lift: the gaze the policy's last action channels drive, the gazed
    # camera training traces, the retina that samples the foveated image out of the lens's
    # frame on a plant, the frozen encoder of that image, the gaze label, and the episode's
    # instruction
    ACTION_SPLIT = "action_split"
    GAZE = "gaze"
    FOVEATED_CAMERA = camera_node("foveated")
    RETINA_SAMPLER = "retina_sampler"
    FROZEN_VISION_ENCODER = "frozen_vision_encoder"
    GAZE_TEACHER = "gaze_teacher"
    INSTRUCTION = "instruction"
    INSTRUCTION_CODE = "instruction_code"


LIFT_NODES: frozenset[str] = frozenset(
    {
        NODE.TICK,
        NODE.ADR,
        NODE.ADR_STEPPER,
        NODE.ARTICULATION,
        NODE.CONSTANTS,
        NODE.EPISODE,
        NODE.GROUND,
        NODE.LIGHTING,
        NODE.OBJ,
        NODE.STATIC,
        NODE.TABLE,
        NODE.NOISE_OP,
        NODE.NOISE_OROT,
        NODE.NOISE_PARAMS,
        NODE.NOISE_Q,
        NODE.NOISE_QD,
        NODE.FK_CLEAN,
        NODE.FK_NOISY,
        NODE.FK_NOMINAL,
        NODE.FK_PALM,
        NODE.OBJECT_STATE,
        NODE.PALM_POSE,
        NODE.HAND2OBJ_DIST,
        NODE.HAND2OBJECT_OBS,
        NODE.NOMINAL_DELTA_CLEAN,
        NODE.NOMINAL_DELTA_NOISY,
        NODE.OBJECT_GOAL_DISTANCE,
        NODE.PROPRIO_CLEAN,
        NODE.TASK_OBS_CLEAN,
        NODE.TASK_OBS_NOISY,
        NODE.ACTION_MAPPING,
        NODE.FABRIC,
        NODE.FABRIC_TARGETS,
        NODE.LAST_ACTIONS,
        NODE.WRENCH,
        NODE.DWELL,
        NODE.FINGER_CURL_PENALTY,
        NODE.HAND_TO_OBJECT_REWARD,
        NODE.IN_SUCCESS,
        NODE.LIFT_REWARD,
        NODE.OBJECT_TO_GOAL_REWARD,
        NODE.OUT_OF_BOUNDS,
        NODE.REWARD_AGG,
        NODE.SUCCESS_METRIC,
        NODE.SUCCESS_TRUNC,
        NODE.TERMINATIONS,
        NODE.TRUE_OBJECTIVE,
    }
)
# the RGB lift vision students' camera rigs: the declared stream names, in declaration order,
# to the graph the student builds (``build_lift_distill_program``); a rig not listed here is
# no declared task and its build is refused
LIFT_DISTILL_RIGS: dict[tuple[str, ...], str] = {
    ("left", "right"): "lift_distill",
    ("left", "wrist"): "lift_distill_left_wrist",
}


def lift_distill_nodes(streams: Sequence[str]) -> frozenset[str]:
    """An RGB lift student's nodes: the teacher's, each stream's camera and preprocessing
    nodes, and the visual randomization every RGB rig carries."""
    return (
        LIFT_NODES
        | {NODE.VISUAL_RANDOMIZATION}
        | {name_fn(stream) for stream in streams for name_fn in (camera_node, image_preproc_node)}
    )


# the left fixed eye rendering depth alone: the camera publishes the policy's depth image
# itself (no RGB preprocessing) and nothing re-colours the scene (depth sees geometry only)
LIFT_DISTILL_DEPTH_NODES: frozenset[str] = LIFT_NODES | {camera_node("left")}
# the teacher: the lift's chains without its hand2object channel, plus the fixture, the goal
# path, the keypoints and the contacts
INSERTION_NODES: frozenset[str] = (LIFT_NODES - {NODE.HAND2OBJECT_OBS}) | {
    NODE.SPAWN_OFFSETS,
    NODE.BOARD,
    NODE.ADR_FRACTION,
    NODE.GOAL,
    NODE.PEG_KEYPOINTS,
    NODE.GOAL_KEYPOINTS,
    NODE.GRASP_FRAME,
    NODE.CONTACT_PENALTY,
    NODE.CONTACT_FORCES,
    NODE.POINTCLOUD,
    NODE.BOARD_POSE,
    NODE.CONTACT_SENSORS,
}
# The BC role uses channels already produced by the insertion graph.
INSERTION_DISTILL_NODES: frozenset[str] = INSERTION_NODES
# the stereo vision student: the teacher's nodes, the stereo rig and the aux labels' nodes
INSERTION_DISTILL_VISION_NODES: frozenset[str] = INSERTION_NODES | {
    camera_node("left"),
    camera_node("right"),
    image_preproc_node("left"),
    image_preproc_node("right"),
    NODE.VISUAL_RANDOMIZATION,
    NODE.OBJECT_ROT_6D,
    NODE.PEG_KEYPOINTS_FLAT,
    NODE.PEG_TIGHT_KEYPOINTS,
    NODE.PEG_TIGHT_KEYPOINTS_FLAT,
    NODE.FINGERTIP_CONTACT_BINARY,
    NODE.OBJECT_TARGET_CONTACT_BINARY,
}
# the visuotactile student: the vision student's nodes plus the TacMap source, the anchors'
# FK and the anchors, and the maps' preprocessing
INSERTION_DISTILL_VISUOTACTILE_NODES: frozenset[str] = INSERTION_DISTILL_VISION_NODES | {
    NODE.SHARPA_TACTILE,
    NODE.TACTILE_ANCHOR_FK,
    NODE.TACTILE_ANCHOR,
    NODE.TACTILE_PREPROC,
}

# suffix -> the penalty node it adds, in graph-name order (tasks/insertion.insertion_graph_name)
INSERTION_PENALTY_BLOCKS = (
    ("_receptacle_penalty", NODE.RECEPTACLE_CONTACT_PENALTY),
    ("_force_penalty", NODE.FINGERTIP_FORCE_PENALTY),
)


def _insertion_programs() -> dict[str, frozenset[str]]:
    """Every insertion graph name (the teacher's and each student's, plus one suffix per
    optional penalty, in order) and its node set. Every penalty subset is registered for
    every base, since a spec, not the builder, decides which penalties a graph builds."""
    programs = {}
    for base, nodes in (
        ("insertion", INSERTION_NODES),
        ("insertion_distill", INSERTION_DISTILL_NODES),
        ("insertion_distill_vision", INSERTION_DISTILL_VISION_NODES),
        ("insertion_distill_visuotactile", INSERTION_DISTILL_VISUOTACTILE_NODES),
    ):
        for mask in range(2 ** len(INSERTION_PENALTY_BLOCKS)):
            chosen = [block for i, block in enumerate(INSERTION_PENALTY_BLOCKS) if mask >> i & 1]
            name = base + "".join(suffix for suffix, _ in chosen)
            programs[name] = nodes | {node for _, node in chosen}
    return programs


# ── reposing ── the lift's chains without its hand2object channel, plus the
# sampled goal, the object/goal keypoints, the contacts and their observations; the center
# error builds no keypoints, and each optional block adds its one node
REPOSING_NODES: frozenset[str] = (LIFT_NODES - {NODE.HAND2OBJECT_OBS}) | {
    NODE.GOAL,
    NODE.OBJECT_KEYPOINTS,
    NODE.GOAL_KEYPOINTS,
    NODE.CONTACT_SENSORS,
    NODE.CONTACT_FORCES,
    NODE.POINTCLOUD,
}
_REPOSING_KEYPOINT_NODES = frozenset({NODE.OBJECT_KEYPOINTS, NODE.GOAL_KEYPOINTS})
# suffix -> the node it adds, in tasks/cspace_reposing.reposing_graph_name's order
_REPOSING_BLOCKS = (
    ("_gravity_anneal", NODE.GRAVITY_ANNEAL),
    ("_contact_gated", NODE.CONTACT_GATED_REWARD),
    ("_force_penalty", NODE.FINGERTIP_FORCE_PENALTY),
)
# a reposing vision student (``_distill_vision``): its teacher's nodes, the stereo rig, the object_rot_6d
# and fingertip contact labels (tasks/student_parts.py) and the peg labels; the visuotactile
# student (``_distill_visuotactile``) adds the TacMap chain
_REPOSING_VISION_STUDENT_NODES = frozenset(
    {
        camera_node("left"),
        camera_node("right"),
        image_preproc_node("left"),
        image_preproc_node("right"),
        NODE.VISUAL_RANDOMIZATION,
        NODE.OBJECT_ROT_6D,
        NODE.FINGERTIP_CONTACT_BINARY,
        NODE.PEG_AUX_KEYPOINTS,
        NODE.PEG_AUX_KEYPOINTS_FLAT,
        NODE.PEG_AUX_TOP2_CENTER_KEYPOINTS_FLAT,
    }
)
_TACTILE_STUDENT_NODES = frozenset(
    {NODE.SHARPA_TACTILE, NODE.TACTILE_ANCHOR_FK, NODE.TACTILE_ANCHOR, NODE.TACTILE_PREPROC}
)


def _reposing_programs() -> dict[str, frozenset[str]]:
    """Every reposing graph name (``reposing`` + ``_center`` for the center error + one
    suffix per optional block, in order) and its node set, and the two students' graphs
    (no registered task builds them; their builders stay as library code)."""
    programs = {}
    for center, base in (
        ("", REPOSING_NODES),
        ("_center", REPOSING_NODES - _REPOSING_KEYPOINT_NODES),
    ):
        for mask in range(2 ** len(_REPOSING_BLOCKS)):
            chosen = [block for i, block in enumerate(_REPOSING_BLOCKS) if mask >> i & 1]
            name = "reposing" + center + "".join(suffix for suffix, _ in chosen)
            programs[name] = base | {node for _, node in chosen}
    # the RS FixedGoal peg lift's students (``RIZON_SHARPA_PEG_LIFT``: the center error, no
    # optional block)
    vision = programs["reposing_center"] | _REPOSING_VISION_STUDENT_NODES
    programs["reposing_center_distill_vision"] = vision
    programs["reposing_center_distill_visuotactile"] = vision | _TACTILE_STUDENT_NODES
    return programs


# the Droid lift (tasks/droid_lift.py): the lift's nodes with the finger contacts publishing the
# critic's hand forces in place of the zeros node, plus the gripper's support height, rewards
# and penalties. Its stereo student adds the left/right rig as the lift's students do
DROID_LIFT_NODES: frozenset[str] = LIFT_NODES | {
    NODE.CONTACTS,
    NODE.OBJECT_SUPPORT_HEIGHT,
    NODE.GRASP_REWARD,
    NODE.ACTION_RATE_PENALTY,
    NODE.CONTACT_PENALTY,
}
DROID_LIFT_DISTILL_NODES: frozenset[str] = (
    DROID_LIFT_NODES
    | {NODE.VISUAL_RANDOMIZATION}
    | {
        name_fn(stream)
        for stream in ("left", "right")
        for name_fn in (camera_node, image_preproc_node)
    }
)
# the clutter lift (task/clutter_lift.py): the lift's nodes on a clutter of objects, with a
# goal set off the table. Its camera tasks add the scene's look, the frozen encoder of the
# camera's image and the instruction: the foveated task (task/foveated_clutter_lift.py) with
# the gazed camera, and the lens camera (its stream "left") and retina that stand in for it on
# a plant, the fixed-camera task (task/fixed_camera_clutter_lift.py) with the camera
# of its one stream, which it names "left" as the students name the camera before the robot.
# Either camera task with touch (task/clutter_touch.py) adds the TacMap chain.
CLUTTER_LIFT_NODES: frozenset[str] = LIFT_NODES | {
    NODE.GOAL,
    NODE.CLUTTER_STATE,
    NODE.SUCCESS_STREAK,
    NODE.NON_FINITE_WORLD,
}
INSTRUCTED_CLUTTER_LIFT_NODES: frozenset[str] = CLUTTER_LIFT_NODES | {
    NODE.FROZEN_VISION_ENCODER,
    NODE.VISUAL_RANDOMIZATION,
    NODE.INSTRUCTION,
    NODE.INSTRUCTION_CODE,
}
FOVEATED_CLUTTER_LIFT_NODES: frozenset[str] = INSTRUCTED_CLUTTER_LIFT_NODES | {
    NODE.ACTION_SPLIT,
    NODE.GAZE,
    NODE.FOVEATED_CAMERA,
    camera_node("left"),
    NODE.RETINA_SAMPLER,
    NODE.GAZE_TEACHER,
}
FIXED_CAMERA_CLUTTER_LIFT_NODES: frozenset[str] = INSTRUCTED_CLUTTER_LIFT_NODES | {
    camera_node("left")
}


# keyed by graph.name — the name passed to engine.build() by the builder
PROGRAM_NODES: dict[str, frozenset[str]] = {
    "lift": LIFT_NODES,
    # each RGB student rig's graph
    **{graph: lift_distill_nodes(streams) for streams, graph in LIFT_DISTILL_RIGS.items()},
    "lift_distill_depth": LIFT_DISTILL_DEPTH_NODES,
    **_insertion_programs(),
    **_reposing_programs(),
    "droid_lift": DROID_LIFT_NODES,
    "droid_lift_distill": DROID_LIFT_DISTILL_NODES,
}
# the so3 object-orientation noise (``object_rot_noise_mode``) builds a program under
# ``<name>_so3``: its nodes and the held bias axis
PROGRAM_NODES.update(
    {f"{name}_so3": nodes | {NODE.NOISE_OROT_AXIS} for name, nodes in list(PROGRAM_NODES.items())}
)
# the clutter lifts refuse the so3 mode, so each has the one graph
PROGRAM_NODES.update(
    {
        "clutter_lift": CLUTTER_LIFT_NODES,
        "foveated_clutter_lift": FOVEATED_CLUTTER_LIFT_NODES,
        "fixed_camera_clutter_lift": FIXED_CAMERA_CLUTTER_LIFT_NODES,
        "tactile_foveated_clutter_lift": FOVEATED_CLUTTER_LIFT_NODES | _TACTILE_STUDENT_NODES,
        "tactile_fixed_camera_clutter_lift": (
            FIXED_CAMERA_CLUTTER_LIFT_NODES | _TACTILE_STUDENT_NODES
        ),
    }
)


class PORT:
    """Deployment-plan port names (the topics a deployed process exposes)."""

    # policy inputs (the raw frames: one per declared RGB stream)
    Q = "q"
    QD = "qd"
    IMG_LEFT_RAW = raw_image_port("left")
    IMG_RIGHT_RAW = raw_image_port("right")
    IMG_WRIST_RAW = raw_image_port("wrist")
    NOMINAL_Q = "nominal_q"
    NOMINAL_FK = "nominal_fk"
    OBJECT_GOAL = "object_goal"
    POLICY_ACTIONS = "policy_actions"
    # policy outputs: the policy images (one per raw frame) and the state channels beside the
    # per-arm FK channels (``arm_port``)
    IMG_LEFT = image_port("left")
    IMG_RIGHT = image_port("right")
    IMG_WRIST = image_port("wrist")
    NOMINAL_DELTA_NOISY = "nominal_delta_noisy"
    LAST_ACTIONS = "last_actions"
    # the visuotactile student's raw TacMap bytes in
    TACTILE_DEFORM_RAW = "sharpa_tactile_deform_raw"
    TACTILE_DEFORM = "sharpa_tactile_deform"
    TACTILE_ANCHOR_XYZ = "sharpa_tactile_anchor_xyz"
    # the instructed policy: the instruction's place in the vocabulary in
    INSTRUCTION_INDEX = "instruction_index"
    # the network's channels out, then where the next foveated image is sampled
    VISION_TOKENS = "vision_tokens"
    INSTRUCTION_CODE = "instruction_code"
    GAZE_STATE = "gaze_state"
    GAZE_ANGLES_DEG = "gaze_angles_deg"
    # policy outputs and fabric inputs
    ARM_TARGET = "arm_target"
    HAND_TARGET = "hand_target"
    # fabric inputs
    DAMPING = "damping"
    ARM_SPEED_SCALE = "arm_speed_scale"
    HAND_SPEED_SCALE = "hand_speed_scale"
    VEL_FACTOR = "vel_factor"
    Q_SEED = "q_seed"
    HOME_TARGET = "home_target"
    TABLE_TRANSFORMS = "table_transforms"
    ENV_ORIGINS = "env_origins"
    # fabric outputs and policy inputs
    FABRIC_Q = "fabric_q"
    FABRIC_QD = "fabric_qd"
    FABRIC_QDD = "fabric_qdd"
    # fabric outputs
    JOINT_POS_TARGET = "joint_pos_target"
    JOINT_VEL_TARGET = "joint_vel_target"
    PALM_POSE = "palm_pose"
    # sim extra outputs
    TERMINATED = "terminated"
    TRUNCATED = "truncated"
    # the task's success truncation, which the sim plants latch into per-episode successes
    SUCCESS = "success"


def validate_stereo_shm_inputs(
    camera_streams: Collection[str], policy_inputs: Collection[str]
) -> None:
    """Require the fixed stereo SHM inputs, allowing unconsumed camera sources."""
    stereo_ports = {PORT.IMG_LEFT_RAW, PORT.IMG_RIGHT_RAW}
    required_inputs = {PORT.Q, PORT.QD, *stereo_ports}
    missing_inputs = required_inputs - set(policy_inputs)
    unsupported_images = {
        port
        for port in policy_inputs
        if camera_stream(port) is not None and port not in stereo_ports
    }
    if not {"left", "right"}.issubset(camera_streams) or missing_inputs or unsupported_images:
        raise ValueError(
            "The stereo SHM plant requires the left and right camera streams "
            f"and policy inputs {sorted(required_inputs)}; got camera streams "
            f"{sorted(camera_streams)}, missing policy inputs {sorted(missing_inputs)}, "
            f"and unsupported image inputs {sorted(unsupported_images)}. "
            "Use the program sim worker for other camera topologies."
        )


POLICY_FROZEN: frozenset[str] = frozenset({PORT.NOMINAL_Q, PORT.NOMINAL_FK, PORT.OBJECT_GOAL})


# the RGB lift students' policy process, per declared rig (``LIFT_DISTILL_RIGS``): the
# robot's joints, each stream's raw frames, the fabric position and the actions in; each
# stream's policy image, the state channels and the targets out (``joint_pos_noisy`` is the
# ``q`` input itself, ``fabric_q`` the fabric position input)
def policy_inputs(streams: Sequence[str]) -> frozenset[str]:
    """An RGB lift student's policy inputs for its declared ``streams``."""
    return (
        POLICY_FROZEN
        | {raw_image_port(stream) for stream in streams}
        | {
            PORT.Q,
            PORT.QD,
            PORT.FABRIC_Q,
            PORT.POLICY_ACTIONS,
        }
    )


def policy_outputs(arm: int, streams: Sequence[str]) -> frozenset[str]:
    """An RGB lift student's policy outputs on ``arm`` for its declared ``streams``; its noisy
    FK position is named for the arm it senses (``arm_port``)."""
    return frozenset({image_port(stream) for stream in streams}) | {
        arm_port(arm, "fk_pos_noisy"),
        PORT.NOMINAL_DELTA_NOISY,
        PORT.LAST_ACTIONS,
        PORT.ARM_TARGET,
        PORT.HAND_TARGET,
    }


# frozen fabric ports whose plan declares a nominal (env-varying draws)
FABRIC_NOMINALS: frozenset[str] = frozenset(
    {PORT.HOME_TARGET, PORT.TABLE_TRANSFORMS, PORT.ENV_ORIGINS}
)
FABRIC_FROZEN: frozenset[str] = FABRIC_NOMINALS | {
    PORT.DAMPING,
    PORT.ARM_SPEED_SCALE,
    PORT.HAND_SPEED_SCALE,
    PORT.VEL_FACTOR,
}
FABRIC_INPUTS: frozenset[str] = FABRIC_FROZEN | {
    PORT.ARM_TARGET,
    PORT.HAND_TARGET,
    PORT.Q_SEED,
}
FABRIC_OUTPUTS: frozenset[str] = frozenset(
    {
        PORT.JOINT_POS_TARGET,
        PORT.JOINT_VEL_TARGET,
        PORT.FABRIC_Q,
        PORT.FABRIC_QD,
        PORT.FABRIC_QDD,
        PORT.PALM_POSE,
    }
)
# the sim complement's other ports are derived from the robot processes
SIM_EXTRA_OUTPUTS: frozenset[str] = frozenset({PORT.TERMINATED, PORT.TRUNCATED, PORT.SUCCESS})


class PROCESS:
    """Deployment-plan process names."""

    POLICY = "policy"
    FABRIC = "fabric"
    SIM = "sim"


class SOURCE:
    """Source names of the fabric's Sourced target ports and the cortex topics."""

    POLICY = "policy"
    CORTEX = "cortex"
    CORTEX_ARM_TARGET = "cortex_arm_target"
    CORTEX_HAND_TARGET = "cortex_hand_target"


class EXTRAS:
    """Keys of the ``get_rewards`` extras dict."""

    ADR_NUM_INCREMENTS = "adr_num_increments"
    IN_SUCCESS_REGION = "in_success_region"
    OBJECT_TO_GOAL_REWARD = "object_to_goal_reward"
    LIFT_REWARD = "lift_reward"
    HAND_TO_OBJECT_REWARD = "hand_to_object_reward"
    FINGER_CURL_PENALTY = "finger_curl_penalty"
    TRUE_OBJECTIVE_MEAN = "true_objective_mean"
    TRUE_OBJECTIVE = "true_objective"


class AUX:
    """Keys of the ``get_observations`` aux dict that the foveated policy's algorithm
    (dex-rl's ``foveated_ppo``) reads by name."""

    # the gaze action that looks at the target, and whether the target is in the camera's field
    GAZE_TEACHER_ACTION = "gaze_teacher_action"
    GAZE_TEACHER_VALID = "gaze_teacher_valid"
    # the digest of the vocabulary the env's instruction indices count
    INSTRUCTION_VOCABULARY_DIGEST = "instruction_vocabulary_digest"


def buffer_key(node: str, attr: str) -> str:
    """The name-form key ``Program.buffer`` / ``Graph.buffer`` read."""
    return f"{node}.{attr}"


# The object's pose: env-relative, the robot base height subtracted, rotation XYZW.
OBJECT_POSE_KEYS = (
    buffer_key(NODE.OBJECT_STATE, "object_pos"),
    buffer_key(NODE.OBJECT_STATE, "object_rot"),
)


def check_contract(graph: Graph) -> None:
    """Raise ValueError unless ``graph`` has exactly its program's node set, plus, beside a
    camera source or the TacMap block, its ``delay_node`` and ``delay_ring_node`` together (a
    stated observation delay).

    Args:
        graph: a built program graph; ``graph.name`` selects the table.
    """
    expected = PROGRAM_NODES.get(graph.name)
    if expected is None:
        known = ", ".join(repr(name) for name in PROGRAM_NODES)
        raise ValueError(f"unknown program {graph.name!r}; the contract knows {known}")
    nodes = set(graph.nodes)
    sources = {
        name for name in expected if name == NODE.SHARPA_TACTILE or name.endswith(camera_node(""))
    }
    pairs = ({delay_node(name), delay_ring_node(name)} for name in sources)
    actual = nodes.difference(*(pair for pair in pairs if pair <= nodes))
    if actual != expected:
        raise ValueError(
            f"program {graph.name!r} graph does not match contract: "
            f"missing {sorted(expected - actual)}; unexpected {sorted(actual - expected)}"
        )


class ADRHandle:
    """The two ADR nodes, kept separate.

    The privileged stepper owns ``adr_level`` (training only); the deployable
    value provider derives the parameters and ``adr_num_increments`` from it.
    The env keys on the stepper, the checkpoint sidecar on the provider, so
    neither side's presence implies the other's here.
    """

    def __init__(self, program: Program) -> None:
        self._program = program
        self.stepper: ADRStepperNode | None = program.graph.nodes.get(NODE.ADR_STEPPER)

    def level_buffer(self) -> torch.Tensor:
        """The stepper's raw ``adr_level`` buffer (raises while unpublished)."""
        return self._program.buffer(buffer_key(NODE.ADR_STEPPER, "adr_level"))

    def num_increments(self) -> torch.Tensor | None:
        """The provider's raw ``adr_num_increments`` buffer; None without a provider."""
        graph = self._program.graph
        if NODE.ADR not in graph.nodes:
            return None
        return graph.buffer(buffer_key(NODE.ADR, "adr_num_increments"))


class FabricHandle:
    """The program's fabric node."""

    def __init__(self, node: FabricNode) -> None:
        self.node = node

    @classmethod
    def resolve(cls, program: Program) -> FabricHandle:
        nodes = program.graph.nodes
        if NODE.FABRIC not in nodes:
            raise RuntimeError(
                f"fabric collision visualization requires a {NODE.FABRIC!r} node in the program graph"
            )
        return cls(nodes[NODE.FABRIC])


class ImageStreamHandle:
    """A single declared RGB stream's preprocessing and policy buffer key."""

    def __init__(self, name: str, node: MonoImagePreproc) -> None:
        self.name = name
        self.node = node

    @property
    def key(self) -> str:
        return buffer_key(image_preproc_node(self.name), "out")

    @property
    def flip(self) -> str:
        return self.node.cfg.flip

    @staticmethod
    def present(node_names: Collection[str], name: str) -> bool:
        """Whether the program declares preprocessing for this RGB stream."""
        return image_preproc_node(name) in node_names

    @classmethod
    def resolve(cls, program: Program, name: str) -> ImageStreamHandle:
        """Resolve one stream, refusing a missing node or a different node kind."""
        key = image_preproc_node(name)
        node = program.graph.nodes[key]
        if not isinstance(node, MonoImagePreproc):
            raise TypeError(f"{key!r} is {type(node).__name__}, not an ImagePreprocNode")
        return cls(name, node)


class PlanHandle:
    """The program's declared deployment plan, if the task declares one."""

    def __init__(self, graph: Graph, processes: Sequence[Process | ComplementProcess]) -> None:
        self._graph = graph
        self.processes = list(processes)

    @classmethod
    def find(cls, program: Program) -> PlanHandle | None:
        plan = program.deployment_plan
        if not plan:  # NO_DEPLOY (the teacher) or None
            return None
        return cls(program.graph, plan)

    def robot_processes(self) -> list[Process]:
        return [
            proc for proc in self.processes if isinstance(proc, Process) and not proc.privileged
        ]

    def frozen_ref_key(self, proc: Process | ComplementProcess, port: str) -> str:
        """The ``node.attr`` (or external) key behind a process's frozen input port."""
        return self._graph.ref_key(proc.inputs[port])
