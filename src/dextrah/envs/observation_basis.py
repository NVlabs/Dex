"""The coordinates an observation channel's ``ObsPart.basis`` keys name, read from the robot.

A channel's width says how many numbers it carries; its basis says which things those
positions address: ordered joints and FK bodies, action spans and the driven link. Two
robots or two modes with equally wide channels differ here, so a checkpoint's structural
observation record (``ProgramEnvCfg.observation_contract``) carries the coordinates its
consumed channels name and refuses a build whose coordinates differ.

A table names a key per coordinate its channel reads; a channel whose fixed meaning its name
already states (an object pose, a goal, a point cloud) names none, and a producer changing that
meaning renames the channel. The values are plain data from the profile, the active hand's
cell rig and the cfg's camera streams; nothing here hashes a whole cfg or scene.
Home positions, FK offsets and their frames, pose reference frames, PCA mean offsets,
depth clip ranges and camera calibration are outside this coordinate identity.

The action basis is an input-encoding check, not a complete action-to-motion contract.
``last_actions`` contains raw policy commands. Mapper choices such as home-centred targets
(``home_palm_pose``), relative-step gain (``max_delta_rad``) and absolute versus relative
hand control (``hand_absolute``) are outside this record; a match does not establish that
the same command produces the same motion. Those choices remain in the run's cfg and task code.

Keys:
    ``JOINTS``: the profile's joint order.
    ``FK_POINTS``: the active arm's primary FK bodies in observation order.
    ``CONTACTS``: the active hand's contact bodies, by name, and their observation order.
    ``ACTION``: the active arm's action mode, arm and hand slices, the driven link of a pose
        mode and the PCA eigenvector digest of ``pose_pca``.
    ``camera_key(stream)``: the cell camera key and literal image flip.
    ``TACTILE``: the TacMap finger order and the anchor link of each map.
"""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING

from dextrah.robots.base import RobotProfile, create_action_layout
from dextrah.robots.cell import active_arm, active_hand

if TYPE_CHECKING:
    from dextrah.envs.program_env_cfg import ProgramEnvCfg
    from dextrah.program.obs_layout import JsonValue

JOINTS = "joints"
FK_POINTS = "fk_points"
CONTACTS = "contacts"
ACTION = "action"
TACTILE = "tactile"
_CAMERA = "camera"

# ``create_action_layout``'s modes: joint targets in the profile's joint order, or a palm
# pose target with the hand's joints or PCA coefficients.
_JOINT_ACTION_MODES = ("cspace", "cspace_principle")
_POSE_ACTION_MODES = ("pose", "pose_pca")


def camera_key(stream: str) -> str:
    """The basis key of the cell camera ``stream`` renders."""
    return f"{_CAMERA}.{stream}"


def observation_coordinate(cfg: ProgramEnvCfg, profile: RobotProfile, key: str) -> JsonValue:
    """The coordinates ``key`` names for ``cfg``'s robot and cameras, as plain data.

    Raises:
        ValueError: an unknown key, a camera key naming a stream ``cfg`` does not render, or
            a key the active hand's rig does not record (a hand with no contacts or tactile).
    """
    family, _, stream = key.partition(".")
    if key == JOINTS:
        return list(profile.cfg.joint_names)
    if key == FK_POINTS:
        arm = profile.get_arm_config(active_arm(profile.cfg))
        return list(arm.fk_body_names["primary"])
    if key == CONTACTS:
        contacts = active_hand(profile.cfg).contacts
        if contacts is None:
            raise ValueError(f"profile {profile.cfg.name!r}: the active hand records no contacts")
        return {"bodies": dict(contacts.bodies), "order": list(contacts.order)}
    if key == ACTION:
        return _action_coordinate(profile)
    if key == TACTILE:
        tactile = active_hand(profile.cfg).tactile
        if tactile is None:
            raise ValueError(
                f"profile {profile.cfg.name!r}: the active hand records no tactile rig"
            )
        return {
            "finger_order": list(tactile.finger_order),
            "anchor_link_names": list(tactile.anchor_link_names),
        }
    if family == _CAMERA and stream:
        if stream not in cfg.cameras:
            raise ValueError(
                f"basis key {key!r}: {type(cfg).__name__} renders no camera stream {stream!r} "
                f"(it renders {sorted(cfg.cameras)})"
            )
        camera = cfg.cameras[stream]
        return {"camera": camera.camera, "flip": camera.flip}
    raise ValueError(f"unknown observation basis key {key!r}")


def _action_coordinate(profile: RobotProfile) -> JsonValue:
    (layout,) = create_action_layout(profile).arm_layouts
    coordinate: dict[str, JsonValue] = {
        "mode": layout.arm_mode,
        "arm": [layout.arm_slice.start, layout.arm_slice.stop],
        "hand": [layout.hand_slice.start, layout.hand_slice.stop],
    }
    if layout.arm_mode in _JOINT_ACTION_MODES:
        return coordinate
    if layout.arm_mode not in _POSE_ACTION_MODES:
        raise ValueError(f"action mode {layout.arm_mode!r} has no observation coordinate")
    arm = profile.get_arm_config(active_arm(profile.cfg))
    coordinate["pose_frame"] = arm.pose_frame
    if layout.arm_mode == "pose_pca":
        pca = active_hand(profile.cfg).pca
        vectors = []
        for row in pca.eigenvectors:
            vectors.append([float(value) for value in row])
        basis = json.dumps(vectors, separators=(",", ":"))
        coordinate["pca_basis_sha256"] = hashlib.sha256(basis.encode()).hexdigest()
    return coordinate
