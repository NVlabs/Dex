"""Base classes for robot profiles and action layout.

RobotProfileCfg: Pure config (@configclass) — Hydra-visible, serializable.
RobotProfile: Runtime model loading and kinematics cache (USD or URDF).
ArmConfig: Per-arm joint range as a (a, b, c) triple (@configclass).
ActionLayout: Schema for decoding raw_action into control targets.
"""

import copy
import dataclasses
import functools
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, List, NamedTuple, Optional, Tuple

if TYPE_CHECKING:
    import torch
    from fabrics_sim.prod.kinematics import Kinematics

# The compat shim: robot profiles construct on deploy machines without Isaac Lab.
from dextrah.compat import configclass

MISSING = dataclasses.MISSING

# =============================================================================
# Arm Configuration (per-arm, indexed access)
# =============================================================================


@configclass
class ArmConfig:
    """Per-arm configuration indexed by position in DFS joint ordering.

    Stores a single (a, b, c) triple where a:b are arm joints and b:c are
    hand joints. DFS guarantees arm comes before hand, contiguous.

    All slice and count properties are derived from joint_range.

    Attributes:
        name: Arm name ("left", "right", "primary"); keys the arm's hand in the robot
            cell's ``hands`` (``dextrah.robots.cell``), which holds its PCA limits.
        joint_range: (arm_start, hand_start, end) into full joint state
        fk_body_names: Dict with "primary" (palm + fingertips) and "collision"
                       (sphere points) frame names of the profile's kinematics model.
        pose_limits: Optional (lower_list, upper_list) for arm pose control mode.
            Workspace limits in Cartesian space (e.g. XYZ + EulerZYX bounds).
            None means use the profile's joint limits (for cspace mode).
        pose_frame: Kinematics-model frame a pose-mode arm target (XYZ + EulerZYX) drives
            and pose_limits are expressed in — the fabric's palm control frame,
            not the FK palm body. None for arms without pose-space control.
        pose_target_frame: Kinematics-model link the pose-mode arm target is expressed in,
            the fabric's `pose_target_frame`, when it is not the model root (the Droid's
            panda_link0). None for a target in the root frame.
    """

    name: str = MISSING
    joint_range: tuple = MISSING  # (arm_start, hand_start, end)
    fk_body_names: dict = MISSING  # {"primary": [...], "collision": [...]}
    pose_limits: tuple = None  # ((lower), (upper)) for pose mode
    pose_frame: str = None  # frame the pose-mode arm target drives
    pose_target_frame: str = None  # frame the pose-mode arm target is expressed in, None = root

    @property
    def all_fk_body_names(self):
        """All FK body names as a flat list (primary + collision)."""
        return self.fk_body_names["primary"] + self.fk_body_names["collision"]

    @property
    def joint_slice(self):
        """All joints for this arm (arm + hand)."""
        return slice(self.joint_range[0], self.joint_range[2])

    @property
    def arm_joint_slice(self):
        """Arm joints only."""
        return slice(self.joint_range[0], self.joint_range[1])

    @property
    def hand_joint_slice(self):
        """Hand joints only."""
        return slice(self.joint_range[1], self.joint_range[2])

    @property
    def num_arm_joints(self):
        return self.joint_range[1] - self.joint_range[0]

    @property
    def num_hand_joints(self):
        return self.joint_range[2] - self.joint_range[1]

    @property
    def num_joints(self):
        """Total joints for this arm (arm + hand)."""
        return self.joint_range[2] - self.joint_range[0]


# =============================================================================
# Robot Profile Config (pure config — Hydra-visible)
# =============================================================================


@configclass
class RobotProfileCfg:
    """Pure config for a robot profile — Hydra-visible, serializable.

    Contains structural information (URDF, joint names, arm configs) and
    experiment context (active_arms, action_mode, base transform).

    Define robot-specific constants (e.g. KUKA_ALLEGRO_PROFILE_CFG) and use
    .replace() in the env cfg to customize per experiment.

    Attributes:
        name: Robot identifier ("kuka_allegro", "rizon4s_sharpa", etc.)
        asset_tree: Bound fabrics-sim tree, matching the robot config's asset_tree.
        urdf_dir: URDF directory name for fabrics_sim path resolution
        urdf_model: URDF model name (e.g. "kuka_allegro")
        joint_names: Public joint order; USD parser order is mapped by name.
        usd_dir: fabrics_sim USD directory name, set together with usd_model
        usd_model: fabrics_sim USD model name. A profile that sets it reads joint limits and
            kinematics from that USD; the URDF still serves other URDF readers (fabric
            collision spheres, link geometry).
        arm_configs: Per-arm configurations (indexed, not named)
        home_position: Home joint positions as list of floats
        head_joint_range: (start, end) tuple or None if no head
        robot_base_pos: Robot base position in world frame
        robot_base_rot: Robot base rotation in world frame (x, y, z, w)
        active_arms: Active arm index, or -1 for all arms (default).
            Int field so Isaac Lab @configclass accepts Hydra int overrides
            without type mismatch. -1 = all arms (dual), 0 = arm 0 (left),
            1 = arm 1 (right). Decoded by RobotProfile.active_arms property.
        action_mode: Control mode ("cspace", "pose", "pose_pca", "cspace_principle")
    """

    name: str = MISSING
    asset_tree: str = MISSING
    urdf_dir: str = MISSING
    urdf_model: str = MISSING
    joint_names: list = MISSING
    arm_configs: list = MISSING
    home_position: list = MISSING
    # Optional composed USD. Profiles without it derive runtime limits and FK from the URDF.
    usd_dir: str | None = None
    usd_model: str | None = None
    # Palm pose (XYZ + EulerZYX) that FK(home_position) produces: the
    # pose-space equivalent of "home" for pose / pose_pca action modes.
    # Optional — robots without pose-space control leave it None.
    home_palm_pose: tuple = None
    head_joint_range: tuple = None
    # Experiment context
    robot_base_pos: tuple = (0.0, 0.0, 0.75)
    robot_base_rot: tuple = (0.0, 0.0, 0.0, 1.0)
    active_arms: int = -1  # -1 = all arms; 0 = arm 0; 1 = arm 1
    action_mode: str = "cspace"


# =============================================================================
# Robot Profile (runtime object)
# =============================================================================


@functools.lru_cache(maxsize=None)
def _usd_kinematics_model(usd_path: str, num_envs: int, device: str) -> "Kinematics":
    """A USD's parsed kinematics model for one batch size and device, built once per process.

    Never evaluated: callers take ``_own_kinematics_workspace``, a Kinematics with its own FK
    buffers and metadata over this model, so profiles share only the fabrics-sim model, its
    builder and the Warp arrays derived from them. Those are shared by every profile of the same
    USD and must not be mutated: nothing enforces it (a Warp array cannot be made read-only), and
    nothing in dextrah or fabrics-sim writes them after the parse. Its retained FK buffers are the
    cache's memory cost, held for the process lifetime per (path, batch size, device). Assets do
    not change while a process runs, and a USD parse costs about 0.15-0.3 s against 0.03 s for a
    URDF; every env build constructs its profiles' kinematics.
    """
    from fabrics_sim.prod.kinematics import Kinematics

    return Kinematics(usd_path, num_envs, thread_across_links=False, device=device)


def _own_kinematics_workspace(model: "Kinematics") -> "Kinematics":
    """An FK workspace over ``model`` whose Python-side metadata is its own.

    ``create_workspace()`` gives the workspace its own FK buffers and adjoints and shares the
    model's Warp arrays and builder, which nothing writes after the parse. Its dict and list
    attributes (``urdf_info`` and the maps and lists derived from it) would alias every other
    profile's, so one deep copy, which keeps their mutual aliasing, makes them this profile's.
    """
    from fabrics_sim.prod.import_urdf import UrdfInfo

    workspace = model.create_workspace()
    metadata = {
        name: value
        for name, value in vars(workspace).items()
        if isinstance(value, (dict, list, UrdfInfo))
    }
    vars(workspace).update(copy.deepcopy(metadata))
    return workspace


@functools.lru_cache(maxsize=None)
def _parse_usd_joints(usd_path: str) -> tuple[tuple[str, ...], tuple[tuple[float, float], ...]]:
    """The joint (cspace) names and (lower, upper) limits a USD's kinematics parse yields.

    Read once per process for each absolute path (every env build reads limits). Immutable, so
    no caller can alter what the next profile reads; validation stays with each profile.
    """
    info = _usd_kinematics_model(usd_path, 1, "cpu").urdf_info
    limits = tuple((lower, upper) for lower, upper in info.cspace_joint_limits)
    return tuple(info.cspace_names), limits


class RobotProfile:
    """Runtime robot profile — constructed from RobotProfileCfg.

    Wraps the config with model loading, cached kinematics, and joint limits.
    USD profiles use the composed stage; URDF profiles load the URDF.

    Nodes access config data via ``self.profile.cfg.*`` and kinematics through
    ``self.profile.get_kinematics()``.

    Raises:
        ValueError: If exactly one of ``cfg.usd_dir`` and ``cfg.usd_model`` is set.
    """

    def __init__(self, cfg: RobotProfileCfg):
        self.cfg = copy.deepcopy(cfg)
        if (self.cfg.usd_dir is None) != (self.cfg.usd_model is None):
            raise ValueError(
                f"profile {self.cfg.name!r} sets usd_dir={self.cfg.usd_dir!r} and "
                f"usd_model={self.cfg.usd_model!r}; set both or neither"
            )
        self._urdf = None
        self._kinematics_cache = {}

    def load_model(self) -> None:
        """Load the configured runtime source and validate its public joint set."""
        if self.cfg.usd_model is None:
            self.load_urdf()
        else:
            self._usd_joint_metadata()

    def _usd_joint_metadata(self) -> tuple[tuple[str, ...], tuple[tuple[float, float], ...]]:
        """This profile's USD joint names and limits, after checking its joint set against them."""
        usd_path = self._usd_path()
        names, limits = _parse_usd_joints(usd_path)
        self._usd_joint_indices(usd_path, list(names), "cpu")
        return names, limits

    def _usd_path(self) -> str:
        """This profile's USD in its asset tree, as an absolute path that keeps the tree's links.

        Lexical, never resolved: tree files link into the Hugging Face cache's extension-less
        blobs, and USD needs the file's extension and its sibling layers.
        """
        from fabrics_sim.utils.path_utils import get_robot_usd_path

        return os.path.abspath(
            get_robot_usd_path(self.cfg.asset_tree, self.cfg.usd_dir, self.cfg.usd_model)
        )

    def load_urdf(self):
        """Load the URDF file via urchin.

        Resolves the URDF path using fabrics_sim path utilities and loads
        it via urchin. After this call, ``profile.urdf`` returns the loaded
        URDF object and ``profile.joint_position_limits`` extracts limits.
        Mesh geometry is parsed on first access to a mesh's ``meshes``, not here:
        most profiles only need joints and links.

        Requires urchin and fabrics_sim to be installed.
        """
        from fabrics_sim.utils.path_utils import get_robot_urdf_path
        from urchin import URDF

        path = get_robot_urdf_path(self.cfg.asset_tree, self.cfg.urdf_dir, self.cfg.urdf_model)
        self._urdf = URDF.load(path, lazy_load_meshes=True)

    @property
    def urdf(self):
        """The loaded urchin URDF object, or None if load_urdf() not called."""
        return self._urdf

    @property
    def joint_position_limits(self) -> Tuple[List[float], List[float]]:
        """Joint position limits from the configured runtime model, in profile joint order.

        Looks each configured (independent) joint up BY NAME, so URDF joints that are not
        public degrees of freedom -- mimic joints, fixed joints, unlisted auxiliaries -- never
        enter the limit vectors (a Robotiq 2F-85 has one master joint and five mimics).

        Returns (lower_limits, upper_limits), each ordered like ``cfg.joint_names``.

        A USD profile reads the limits its USD's kinematics parse yields, parsed once per
        process; a URDF profile needs load_urdf().

        Raises:
            RuntimeError: If a URDF profile's load_urdf() has not been called.
            ValueError: If a configured joint is missing from the URDF, is listed twice, is not
                revolute/prismatic/continuous, or carries no limit; or if a USD's joint set is
                not the profile's.
        """
        if self.cfg.usd_model is not None:
            limits = dict(zip(*self._usd_joint_metadata(), strict=True))
            lower = [limits[name][0] for name in self.cfg.joint_names]
            upper = [limits[name][1] for name in self.cfg.joint_names]
            return lower, upper
        if self._urdf is None:
            raise RuntimeError("URDF not loaded. Call profile.load_urdf() first.")
        names = list(self.cfg.joint_names)
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(f"profile joint_names contains duplicates: {duplicates}")
        by_name = {j.name: j for j in self._urdf.joints}
        missing = [n for n in names if n not in by_name]
        if missing:
            raise ValueError(f"profile joints missing from URDF: {missing}")
        lower, upper = [], []
        for n in names:
            joint = by_name[n]
            if joint.joint_type not in ("revolute", "prismatic", "continuous"):
                raise ValueError(
                    f"profile joint {n!r} is {joint.joint_type}, not an actuated joint"
                )
            if joint.mimic is not None:
                raise ValueError(
                    f"profile joint {n!r} is a URDF mimic of {joint.mimic.joint!r}; mimic joints are not "
                    "independent degrees of freedom and cannot be listed in joint_names"
                )
            if joint.limit is None or joint.limit.lower is None or joint.limit.upper is None:
                raise ValueError(f"profile joint {n!r} has no position limits in the URDF")
            lower.append(float(joint.limit.lower))
            upper.append(float(joint.limit.upper))
        return (lower, upper)

    @property
    def mimic_joints(self) -> "dict[str, tuple[str, float, float]]":
        """URDF mimic constraints ``{mimic_joint: (parent_joint, multiplier, offset)}``, in URDF order.

        Mimic joints are not public degrees of freedom. The program env writes one only at a
        reset, seeded on its constraint, and the simulator's mimic constraint moves it otherwise.
        `profile_sim_joint_indices` lets a profile leave out a mimic of its own joints for that
        reason, and `mimic_expansion` widens FK inputs by these equations. URDF profiles require load_urdf(). A USD profile returns `{}`, so it
        must list every simulation joint (neither Kuka-Allegro's nor Rizon-Sharpa's URDF defines
        a mimic).
        """
        if self.cfg.usd_model is not None:
            return {}
        if self._urdf is None:
            raise RuntimeError("URDF not loaded. Call profile.load_urdf() first.")
        out = {}
        for j in self._urdf.joints:
            m = j.mimic
            if m is not None:
                out[j.name] = (
                    m.joint,
                    float(m.multiplier if m.multiplier is not None else 1.0),
                    float(m.offset if m.offset is not None else 0.0),
                )
        return out

    @property
    def active_arms(self) -> List[int]:
        """Active arm indices, decoded from cfg.active_arms.

        cfg.active_arms is int: -1 = all arms, >= 0 = single arm index.
        Also handles list (programmatic use) for convenience.

        Raises:
            TypeError: an arm that is not an int (``0.5``, ``"1"``, ``True``) — refused, never
                coerced into an index.
        """
        val = self.cfg.active_arms
        arms = val if isinstance(val, list) else [val]
        for arm in arms:
            if type(arm) is not int:
                raise TypeError(f"active_arms {val!r}: arm {arm!r} is not an int index")
        if isinstance(val, list):
            return list(val)
        if val < 0:
            return list(range(self.num_arms))
        return [val]

    @property
    def num_arms(self):
        return len(self.cfg.arm_configs)

    @property
    def num_joints(self):
        return len(self.cfg.joint_names)

    def get_kinematics(self, num_envs, device) -> "tuple[Kinematics, torch.Tensor | None]":
        """Get or create the shared Kinematics object and its joint permutation.

        Lazy-constructed on first call. Cached by (num_envs, device) for reuse
        by multiple FK nodes sharing the same profile. A USD profile's kinematics is a fresh
        workspace over the process's one parse of that USD (``_usd_kinematics_model``), with
        its own FK buffers and metadata (``_own_kinematics_workspace``).

        Returns ``(kinematics, joint_indices)``. The kinematics' joint (cspace) order is its
        model parser's. ``joint_indices`` is None for a URDF profile (whose ``joint_names``
        are the URDF's DFS order by convention) and for a USD whose order is
        ``cfg.joint_names``; otherwise joint positions and
        velocities in profile order enter the kinematics as ``q.index_select(1, joint_indices)``,
        and its Jacobian columns stay in the parser's order.

        Raises:
            ValueError: If a USD's joint set is not the profile's ``joint_names``.
        """
        from fabrics_sim.prod.kinematics import Kinematics
        from fabrics_sim.utils.path_utils import get_robot_urdf_path

        cache_key = (num_envs, str(device))
        if cache_key not in self._kinematics_cache:
            if self.cfg.usd_model is None:
                model_path = get_robot_urdf_path(
                    self.cfg.asset_tree, self.cfg.urdf_dir, self.cfg.urdf_model
                )
                kin = Kinematics(model_path, num_envs, thread_across_links=False, device=device)
                joint_indices = None
            else:
                model_path = self._usd_path()
                kin = _own_kinematics_workspace(
                    _usd_kinematics_model(model_path, num_envs, str(device))
                )
                joint_indices = self._usd_joint_indices(
                    model_path, list(kin.urdf_info.cspace_names), device
                )
            self._kinematics_cache[cache_key] = (kin, joint_indices)
        return self._kinematics_cache[cache_key]

    def _usd_joint_indices(self, model_path, parsed_names, device) -> "torch.Tensor | None":
        """Profile-to-parser joint permutation of a USD, or None when the orders agree."""
        import torch

        names = list(self.cfg.joint_names)
        missing = [n for n in names if n not in parsed_names]
        extra = [n for n in parsed_names if n not in names]
        if missing or extra or len(set(names)) != len(names):
            raise ValueError(
                f"USD {model_path} joints do not match profile {self.cfg.name!r}: "
                f"missing from the USD {missing}, not in the profile {extra}"
                + ("" if len(set(names)) == len(names) else ", profile joint_names has duplicates")
            )
        if parsed_names == names:
            return None
        by_name = {name: i for i, name in enumerate(names)}
        return torch.tensor([by_name[n] for n in parsed_names], device=device, dtype=torch.long)

    def get_arm_config(self, arm_idx: int) -> ArmConfig:
        """Get configuration for arm by index."""
        if arm_idx < 0 or arm_idx >= len(self.cfg.arm_configs):
            raise IndexError(f"arm_idx {arm_idx} out of range for {len(self.cfg.arm_configs)} arms")
        return self.cfg.arm_configs[arm_idx]


class MimicExpansion(NamedTuple):
    """The profile joints as a URDF kinematics with mimic joints reads them (`mimic_expansion`).

    Each field is as wide as the kinematics: its joint c reads
    ``q[:, columns[c]] * scales[c] + offsets[c]``, the identity for a profile joint and the
    URDF mimic equation for a mimic joint. Velocities take the scale only.
    """

    columns: "torch.Tensor"  # (C,) long, the profile column each kinematics joint reads
    scales: "torch.Tensor"  # (C,) the mimic multipliers, 1 for a profile joint
    offsets: "torch.Tensor"  # (C,) the mimic offsets, 0 for a profile joint


def mimic_expansion(
    profile: RobotProfile, kinematics: "Kinematics", device: "torch.device | str"
) -> "MimicExpansion | None":
    """Map the profile joints onto a URDF kinematics that also models mimic joints.

    Returns None when the kinematics is as wide as the profile, else the `MimicExpansion`.

    Raises:
        ValueError: If a kinematics joint is neither a profile joint nor a mimic of one.
    """
    import torch

    if kinematics.cspace_dim == len(profile.cfg.joint_names):
        return None
    # The kinematics reads all of its joints from q, so a narrower q would leave the mimic
    # joints reading past each row.
    if profile.urdf is None:
        profile.load_urdf()
    profile_columns = {name: i for i, name in enumerate(profile.cfg.joint_names)}
    mimics = profile.mimic_joints
    columns, scales, offsets = [], [], []
    for name in kinematics.urdf_info.cspace_names:
        parent, scale, offset = mimics.get(name, (name, 1.0, 0.0))
        if parent not in profile_columns:
            raise ValueError(
                f"kinematics joint {name!r} is neither a profile joint nor a mimic of one"
            )
        columns.append(profile_columns[parent])
        scales.append(scale)
        offsets.append(offset)
    return MimicExpansion(
        columns=torch.tensor(columns, dtype=torch.long, device=device),
        scales=torch.tensor(scales, device=device),
        offsets=torch.tensor(offsets, device=device),
    )


# =============================================================================
# Action Layout (maps raw_action to control targets)
# =============================================================================


@dataclass
class ArmActionLayout:
    """Describes how one arm's portion of raw_action maps to control targets.

    Attributes:
        arm_slice: Indices into raw_action for arm control target
        hand_slice: Indices into raw_action for hand control target
        arm_mode: Control mode for arm ("cspace", "pose", "pose_pca", etc.)
        arm_limits: Optional (lower_list, upper_list) for arm lerp.
            None means pass raw action through (no lerp).
        hand_limits: Optional (lower_list, upper_list) for hand lerp.
            None means pass raw action through (no lerp).
    """

    arm_slice: slice
    hand_slice: slice
    arm_mode: str
    arm_limits: Optional[tuple] = None
    hand_limits: Optional[tuple] = None

    @property
    def arm_dim(self) -> int:
        return self.arm_slice.stop - self.arm_slice.start

    @property
    def hand_dim(self) -> int:
        return self.hand_slice.stop - self.hand_slice.start

    @property
    def total_dim(self) -> int:
        return self.arm_dim + self.hand_dim


@dataclass
class ActionLayout:
    """Describes how raw_action tensor maps to all control targets.

    Attributes:
        arm_layouts: Layout for each arm (indexed, not named)
        total_dim: Total action dimension
    """

    arm_layouts: List[ArmActionLayout]
    total_dim: int = 0

    def get_arm_layout(self, arm_idx: int) -> ArmActionLayout:
        """Get action layout for arm by index."""
        if arm_idx < 0 or arm_idx >= len(self.arm_layouts):
            raise IndexError(f"arm_idx {arm_idx} out of range for {len(self.arm_layouts)} arms")
        return self.arm_layouts[arm_idx]


def _slice_joint_limits(
    joint_lower: List[float],
    joint_upper: List[float],
    s: slice,
) -> Optional[Tuple[List[float], List[float]]]:
    """Extract joint limits for a slice, returning (lower, upper) lists.

    Returns None if joint limits are not available (URDF not loaded).
    """
    if joint_lower is None or joint_upper is None:
        return None
    return (joint_lower[s], joint_upper[s])


def create_action_layout(profile: RobotProfile) -> ActionLayout:
    """Create ActionLayout from profile config.

    Reads active_arms and action_mode from the profile config.

    Populates per-arm limits on each ArmActionLayout from:
    - URDF joint limits (for cspace arm/hand targets)
    - ArmConfig.pose_limits (for pose arm targets)
    - the arm's hand rig in the robot's cell, ``HandPcaCfg.limits`` (for PCA hand
      targets), found by profile name in the robots index (``dextrah.robots.robot_cell``)

    Args:
        profile: Runtime robot profile

    Returns:
        ActionLayout configured for the profile's active arms and action mode
    """
    active_arms = profile.active_arms
    action_mode = profile.cfg.action_mode

    # A USD profile always resolves its limits; a URDF profile once load_urdf() ran.
    joint_lower, joint_upper = None, None
    if profile.cfg.usd_model is not None or profile.urdf is not None:
        joint_lower, joint_upper = profile.joint_position_limits

    arm_layouts = []
    offset = 0

    for arm_idx in active_arms:
        arm_cfg = profile.get_arm_config(arm_idx)

        if action_mode == "cspace":
            arm_dim = arm_cfg.num_arm_joints
            arm_limits = _slice_joint_limits(joint_lower, joint_upper, arm_cfg.arm_joint_slice)
            hand_dim = arm_cfg.num_hand_joints
            hand_limits = _slice_joint_limits(joint_lower, joint_upper, arm_cfg.hand_joint_slice)
        elif action_mode == "pose_pca":
            arm_dim = 6  # XYZ + EulerZYX
            arm_limits = arm_cfg.pose_limits
            from dextrah.robots import robot_cell

            pca = robot_cell(profile.cfg.name).hands[arm_cfg.name].pca
            if pca is None:
                raise ValueError(
                    f"action_mode='pose_pca' requires a PCA basis on the "
                    f"{profile.cfg.name!r} cell's hand '{arm_cfg.name}' (arm {arm_idx})"
                )
            hand_dim = len(pca.limits[0])
            hand_limits = pca.limits
        elif action_mode == "pose":
            arm_dim = 6
            arm_limits = arm_cfg.pose_limits
            hand_dim = arm_cfg.num_hand_joints
            hand_limits = _slice_joint_limits(joint_lower, joint_upper, arm_cfg.hand_joint_slice)
        elif action_mode == "cspace_principle":
            arm_dim = arm_cfg.num_arm_joints
            arm_limits = _slice_joint_limits(joint_lower, joint_upper, arm_cfg.arm_joint_slice)
            hand_dim = arm_cfg.num_hand_joints + 1
            # Principle direction hand limits: joint limits + [-1, 1] for principle
            jl = _slice_joint_limits(joint_lower, joint_upper, arm_cfg.hand_joint_slice)
            if jl is not None:
                hand_limits = (
                    list(jl[0]) + [-1.0],
                    list(jl[1]) + [1.0],
                )
            else:
                hand_limits = None
        else:
            raise ValueError(
                f"Unknown action_mode: {action_mode}. "
                "Expected 'cspace', 'pose', 'pose_pca', or 'cspace_principle'."
            )

        arm_slice = slice(offset, offset + arm_dim)
        offset += arm_dim
        hand_slice = slice(offset, offset + hand_dim)
        offset += hand_dim

        arm_layouts.append(
            ArmActionLayout(
                arm_slice=arm_slice,
                hand_slice=hand_slice,
                arm_mode=action_mode,
                arm_limits=arm_limits,
                hand_limits=hand_limits,
            )
        )

    return ActionLayout(arm_layouts=arm_layouts, total_dim=offset)
