"""Kinematics and constants nodes for the program graph.

- ``FKRuntimeNode`` builds the shared kinematics object at construction
  (``profile.get_kinematics`` — the profile is ambient on the graph) and
  produces per-arm ``arm_{i}_pos`` / ``arm_{i}_vel`` / ``arm_{i}_all_pos``,
  plus ``arm_{i}_quat`` (xyzw) under ``include_orientation``.
  Clean and noisy are two instances, not a variant switch. Its
  ``point_offsets`` move primary FK points off their bodies' origins
  (``FkPointOffsetCfg``).
- ``FKBodyPoseNode`` runs its own FK and publishes the pose of the links
  its cfg names in the profile's kinematic model (its USD, else its URDF)
  — any link, not only the profile's FK bodies.
- ``PalmPoseNode`` (pose_pca: measured position ++ commanded orientation)
  and ``PalmPoseFromFKNode`` (cspace: measured position ++ the measured
  orientation of the fabric's palm control frame as Euler ZYX) are the two
  palm-pose feedbacks; ``quat_xyzw_to_euler_zyx`` is the fabric's Euler
  convention, and the control frame — not the palm FK body, a fixed
  rotation away in the kinematic model — is the frame the fabric's palm pose and the pose_pca
  palm targets are expressed in.
- ``FKNominalNode`` is FK at the home configuration, at the primary bodies'
  origins. It resolves its kinematics input at construction, and its only
  input (``home_joint_pos``) never invalidates, so the memo makes it
  compute-once.
- ``ConstantsNode`` likewise: no inputs, computes once on first pull.
  It does NOT produce joint limits — action mapping takes profile-derived
  limit tensors as plain ctor args.

Every FK output is a copy: ``RobotKinematics.apply`` returns a view of the
kinematics object's workspace, and every FK node on a graph shares that
object (``profile.get_kinematics`` caches one per ``(num_envs, device)``),
so a plain slice of it would be overwritten by the next FK node's call.
Tensor-index selection (``link_transforms[:, idx]``) is that copy.

Joint positions and velocities enter the kinematics in its model's joint order:
``profile.get_kinematics`` returns the profile-to-model permutation with it
(``None`` when the orders agree), applied by ``_to_kinematics_order``. The FK
nodes also widen them to a URDF model's mimic joints (``mimic_expansion``),
which the Droid's URDF kinematics models for its five Robotiq mimics.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from dex_tensors.engine import NodeCfg, OutTensor, Ref

from dextrah.geometry.transforms import (
    quat_apply_xyzw,
    quat_conj_xyzw,
    quat_xyzw_to_euler_zyx,
)
from dextrah.program.bases import ComputeNode, require_cfg
from dextrah.robots.base import MimicExpansion, mimic_expansion
from dextrah.robots.cell import (
    ARM_SPAWN_SIDE,
    FkPointOffsetCfg,
    active_arm,
    env_arm_index,
)


def _kinematics_buffer(profile, joint_indices, num_envs: int, device) -> torch.Tensor | None:
    """The preallocated profile-to-model reorder buffer, or None when no reorder is needed."""
    if joint_indices is None:
        return None
    return torch.empty(num_envs, profile.num_joints, device=device)


def _to_kinematics_order(q: torch.Tensor, joint_indices, out) -> torch.Tensor:
    """``q`` (profile joint order) in the kinematics' joint order, written into ``out``."""
    if joint_indices is None:
        return q
    return torch.index_select(q, 1, joint_indices, out=out)


def _kinematics_input(
    profile, kinematics, joint_indices, num_envs: int, device
) -> tuple[MimicExpansion | None, torch.Tensor | None]:
    """The model's mimic expansion (``mimic_expansion``) and the preallocated buffer q takes on
    its way into the kinematics: kinematics-wide under an expansion, profile-wide under a
    reorder, else None."""
    expansion = mimic_expansion(profile, kinematics, device)
    if expansion is None:
        return None, _kinematics_buffer(profile, joint_indices, num_envs, device)
    return expansion, torch.empty(num_envs, kinematics.cspace_dim, device=device)


def _to_kinematics_joints(
    q: torch.Tensor, joint_indices, expansion: MimicExpansion | None, out, *, velocity: bool
) -> torch.Tensor:
    """``q`` (profile joint order) as the kinematics reads it, written into ``out``: in the
    model's joint order, or widened to a URDF model's mimic joints by their mimic equations
    (``mimic_expansion``, a velocity taking the scale only)."""
    if expansion is None:
        return _to_kinematics_order(q, joint_indices, out)
    q = torch.index_select(q, 1, expansion.columns, out=out).mul_(expansion.scales)
    return q if velocity else q.add_(expansion.offsets)


def _point_offsets_by_arm(
    profile, kinematics, point_offsets: tuple[FkPointOffsetCfg, ...], who: str, device
) -> dict[int, tuple[torch.Tensor, ...]]:
    """Per arm whose primary FK points ``point_offsets`` move: the moved points' slots in the
    arm's primary list, their frame bodies' kinematics indices and the offsets ``(k, 3)``. A
    point body that is no arm's primary FK body, or a frame body the model lacks, is refused."""
    primaries = [list(arm_cfg.fk_body_names["primary"]) for arm_cfg in profile.cfg.arm_configs]
    unknown = [
        o.point_body
        for o in point_offsets
        if not any(o.point_body in primary for primary in primaries)
    ]
    if unknown:
        raise ValueError(
            f"{who}: point_offsets move {unknown}, which no arm lists as a primary FK body {primaries}"
        )
    by_arm = {}
    for i, primary in enumerate(primaries):
        moved = [o for o in point_offsets if o.point_body in primary]
        if moved:
            by_arm[i] = (
                torch.tensor([primary.index(o.point_body) for o in moved], device=device),
                _link_indices(kinematics, tuple(o.frame_body for o in moved), who, device),
                torch.tensor([o.offset_m for o in moved], dtype=torch.float32, device=device),
            )
    return by_arm


def _offset_fk_points(
    positions: torch.Tensor, link_transforms: torch.Tensor, offsets: tuple[torch.Tensor, ...]
) -> None:
    """Move the points ``offsets`` names in ``positions`` ``(N, primary, 3)``, in place:
    ``pos + R(frame_body) @ offset``."""
    slots, frames, offsets_m = offsets
    frame_quats = link_transforms[:, frames, 3:7]
    positions[:, slots] += quat_apply_xyzw(
        frame_quats, offsets_m.expand(frame_quats.shape[0], -1, -1)
    )


class FKRuntimeNode(ComputeNode):
    """(q[, qd]) → per-arm FK positions (and velocities via the Jacobian).
    ``include_orientation`` adds ``arm_{i}_quat``: the primary bodies'
    orientations as xyzw quaternions, ``(N, primary * 4)``, in the body
    order of `arm_{i}_pos`. `cfg.point_offsets` move points of `arm_{i}_pos`
    only. `arm_{i}_vel` and `arm_{i}_all_pos` (the hand-to-object distances' input)
    stay at the link origins: the offsets move the primary positions alone."""

    def __init__(
        self, cfg: FKRuntimeNodeCfg, *, joint_pos: Ref, joint_vel: Ref | None = None
    ) -> None:
        self.joint_pos = joint_pos
        self.joint_vel = joint_vel
        profile = self.profile
        device = self.info.device
        self._kinematics, self._joint_indices = profile.get_kinematics(self.info.num_envs, device)
        self._mimic_expansion, self._q_kin = _kinematics_input(
            profile, self._kinematics, self._joint_indices, self.info.num_envs, device
        )
        self._qd_kin = None if self._q_kin is None else torch.empty_like(self._q_kin)
        self._point_offsets = _point_offsets_by_arm(
            profile, self._kinematics, cfg.point_offsets, "FKRuntimeNode", device
        )
        self._primary_indices = {}
        self._all_indices = {}
        for i, arm_cfg in enumerate(profile.cfg.arm_configs):
            self._primary_indices[i] = torch.tensor(
                [self._kinematics.get_link_index(n) for n in arm_cfg.fk_body_names["primary"]],
                device=device,
            )
            setattr(self, f"arm_{i}_pos", OutTensor())
            if cfg.include_orientation:
                setattr(self, f"arm_{i}_quat", OutTensor())
            if joint_vel is not None:
                setattr(self, f"arm_{i}_vel", OutTensor())
            if cfg.include_all_bodies:
                self._all_indices[i] = torch.tensor(
                    [self._kinematics.get_link_index(n) for n in arm_cfg.all_fk_body_names],
                    device=device,
                )
                setattr(self, f"arm_{i}_all_pos", OutTensor())

    def compute(self) -> None:
        from fabrics_sim.taskmaps.robot_frame_origins_taskmap import RobotKinematics

        q = _to_kinematics_joints(
            self.joint_pos, self._joint_indices, self._mimic_expansion, self._q_kin, velocity=False
        )
        link_transforms, jacobians = RobotKinematics.apply(q, self._kinematics)
        N = q.shape[0]
        for i, idx in self._primary_indices.items():
            n_links = len(idx)
            positions = link_transforms[:, idx, :3]
            if i in self._point_offsets:
                _offset_fk_points(positions, link_transforms, self._point_offsets[i])
            setattr(self, f"arm_{i}_pos", positions.reshape(N, n_links * 3))
            if self.cfg.include_orientation:
                setattr(self, f"arm_{i}_quat", link_transforms[:, idx, 3:7].reshape(N, n_links * 4))
            if self.joint_vel is not None:
                # Jacobian columns are the kinematics' joints (mimics included), so qd is too
                qd = _to_kinematics_joints(
                    self.joint_vel,
                    self._joint_indices,
                    self._mimic_expansion,
                    self._qd_kin,
                    velocity=True,
                )
                J = jacobians[:, idx, :, :].transpose(2, 3).reshape(N, n_links * 3, q.shape[1])
                setattr(self, f"arm_{i}_vel", torch.bmm(J, qd.unsqueeze(-1)).squeeze(-1))
            if i in self._all_indices:
                all_idx = self._all_indices[i]
                setattr(
                    self,
                    f"arm_{i}_all_pos",
                    link_transforms[:, all_idx, :3].reshape(N, len(all_idx) * 3),
                )


@dataclass(kw_only=True)
class FKRuntimeNodeCfg(NodeCfg):
    class_type = FKRuntimeNode
    include_all_bodies: bool = False  # publish arm_{i}_all_pos in the profile's all-FK-body order
    include_orientation: bool = False  # adds arm_{i}_quat (N, primary*4), xyzw
    # Primary FK points moved off their body origins: the active hand's fk_point_offsets.
    point_offsets: tuple[FkPointOffsetCfg, ...]

    def __post_init__(self) -> None:
        super().__post_init__()
        # A point moves by one offset: a point body named twice is refused.
        bodies = [o.point_body for o in self.point_offsets]
        repeated = sorted({body for body in bodies if bodies.count(body) > 1})
        if repeated:
            raise ValueError(
                f"FKRuntimeNodeCfg.point_offsets: point bodies {repeated} are named more than once"
            )


def _fixed_frame_from_root(
    profile, link_name: str, num_envs: int, device
) -> tuple[torch.Tensor, torch.Tensor]:
    """The rotation (xyzw) and origin that take root-frame positions ``(N, 3)`` into
    ``link_name``'s frame, ``(1, 4)`` and ``(3,)``: FK at the home configuration, for a link
    fixed to the kinematics root. A link that FK moves at another configuration is refused."""
    from fabrics_sim.taskmaps.robot_frame_origins_taskmap import RobotKinematics

    kinematics, joint_indices = profile.get_kinematics(num_envs, device)
    expansion, q_kin = _kinematics_input(profile, kinematics, joint_indices, num_envs, device)
    index = _link_indices(kinematics, (link_name,), "PalmPoseNode", device)[0]
    home = torch.tensor(profile.cfg.home_position, dtype=torch.float32, device=device)
    poses = []
    for q_profile in (home, home + 0.1):
        q = _to_kinematics_joints(
            q_profile.repeat(num_envs, 1), joint_indices, expansion, q_kin, velocity=False
        )
        link_transforms, _ = RobotKinematics.apply(q, kinematics)
        poses.append(link_transforms[0, index].clone())
    if not torch.allclose(poses[0], poses[1], atol=1e-6):
        raise ValueError(
            f"PalmPoseNode: pose_target_frame {link_name!r} moves with the joints; the frame "
            "the pose targets are expressed in must be fixed to the kinematics root"
        )
    return quat_conj_xyzw(poses[0][3:7]).unsqueeze(0), poses[0][:3]


class PalmPoseNode(ComputeNode):
    """The cortex's task-space feedback: measured palm position ++
    COMMANDED palm orientation. The
    position comes from FK on the MEASURED joint state (fresh from the
    plant every tick — no fabric-reset staleness), the orientation from
    the currently SELECTED arm target, so pick_place convergence checks
    use measured translation and selected orientation in both cortex and policy modes.
    ``cfg.palm_index`` is the palm's position in the profile's primary FK
    list — Kuka-Allegro leads with it, Rizon-Sharpa ends with it — so the
    slice is never assumed.

    The orientation is always a pose-target EulerZYX of the arm's
    ``pose_frame`` (the fabric's palm control frame), read off the target
    per the profile's action mode:

    - ``pose_pca`` and ``pose``: the target IS a palm pose (XYZ+EulerZYX),
      and its orientation passes through.
    - ``cspace``: the target is the arm's joint vector, so the orientation
      is FK of ``pose_frame`` at those commanded joints. The hand joints
      are zeroed in that FK: the palm sits upstream of every one of them.
      A profile whose kinematics has URDF mimic joints is refused, because
      that FK does not widen q to them.

    Any other mode is refused at construction — a joint-space vector must
    never be published as an orientation. ``PalmPoseFromFKNode`` is the
    measured twin: the action-fabric block's cspace palm pose.

    The FK position is in the kinematics root. Under the pose modes an arm whose
    ``pose_target_frame`` names another link fixed to the root (the Droid's panda_link0,
    yawed 180 degrees from base_link) has it moved into that frame, so both halves of the
    palm pose are in the frame the pose targets are expressed in."""

    def __init__(self, cfg: PalmPoseNodeCfg, *, fk_pos: Ref, arm_target: Ref) -> None:
        self.fk_pos = fk_pos  # (N, primary*3), the palm at cfg.palm_index
        self.arm_target = arm_target  # (N, 6) XYZ+EulerZYX | (N, n_arm) joints
        self._palm = slice(3 * cfg.palm_index, 3 * cfg.palm_index + 3)
        # declared: training never reads it, the plan export records its shape
        self.palm_pose = OutTensor(shape=(self.info.num_envs, 6), dtype=torch.float32)
        profile = self.profile
        mode = profile.cfg.action_mode
        arm_cfg = profile.get_arm_config(active_arm(profile.cfg))
        # (rotation, origin) taking the FK position into the pose target frame, None in the root
        self._target_from_root: tuple[torch.Tensor, torch.Tensor] | None = None
        if mode in ("pose_pca", "pose"):
            self._commanded_euler = self._pose_target_euler
            if arm_cfg.pose_target_frame is not None:
                self._target_from_root = _fixed_frame_from_root(
                    profile, arm_cfg.pose_target_frame, self.info.num_envs, self.info.device
                )
        elif mode == "cspace":
            if arm_cfg.pose_frame is None:
                raise ValueError(
                    f"PalmPoseNode: arm {arm_cfg.name!r} declares no pose_frame; "
                    "cspace targets need the frame whose orientation to publish"
                )
            device = self.info.device
            self._kinematics, self._joint_indices = profile.get_kinematics(
                self.info.num_envs, device
            )
            # The commanded q below is not widened to a URDF model's mimic joints, so the
            # kinematics would read them past each env's row.
            if mimic_expansion(profile, self._kinematics, device) is not None:
                raise ValueError(
                    "PalmPoseNode: action_mode 'cspace' does not widen the commanded joints to "
                    f"the kinematics' mimic joints {list(profile.mimic_joints)}"
                )
            self._pose_frame = self._kinematics.get_link_index(arm_cfg.pose_frame)
            self._arm_joint_slice = arm_cfg.arm_joint_slice
            self._q_commanded = torch.zeros(self.info.num_envs, profile.num_joints, device=device)
            self._q_kin = _kinematics_buffer(
                profile, self._joint_indices, self.info.num_envs, device
            )
            self._commanded_euler = self._cspace_target_euler
        else:
            raise ValueError(
                f"PalmPoseNode: action_mode {mode!r} has no palm-target "
                "semantics; expected 'pose_pca', 'pose' or 'cspace'"
            )

    def compute(self) -> None:
        palm_pos = self.fk_pos[:, self._palm]
        if self._target_from_root is not None:
            quat_xyzw, origin = self._target_from_root
            palm_pos = quat_apply_xyzw(quat_xyzw, palm_pos - origin)
        self.palm_pose = torch.cat([palm_pos, self._commanded_euler()], dim=-1)

    def _pose_target_euler(self) -> torch.Tensor:
        return self.arm_target[:, 3:6]

    def _cspace_target_euler(self) -> torch.Tensor:
        from fabrics_sim.taskmaps.robot_frame_origins_taskmap import RobotKinematics
        from fabrics_sim.utils.rotation_utils import (
            matrix_to_euler,
            quaternion_to_matrix,
        )

        self._q_commanded[:, self._arm_joint_slice].copy_(self.arm_target)
        q = _to_kinematics_order(self._q_commanded, self._joint_indices, self._q_kin)
        link_transforms, _ = RobotKinematics.apply(q, self._kinematics)
        quat_xyzw = link_transforms[:, self._pose_frame, 3:7]
        # the fabric's own conversions (wxyz quaternion -> matrix -> EulerZYX)
        # so the convention is the one its pose targets use
        return matrix_to_euler(quaternion_to_matrix(torch.roll(quat_xyzw, 1, dims=-1)))


@dataclass(kw_only=True)
class PalmPoseNodeCfg(NodeCfg):
    class_type = PalmPoseNode
    palm_index: int  # the palm's index in the primary FK list


class FKNominalNode(ComputeNode):
    """FK at the home configuration, at the primary bodies' origins. It takes no point offsets:
    the nominal delta is measured from the home bodies' origins. Compute-once falls out of the
    memo: `home_joint_pos` never invalidates."""

    def __init__(self, cfg: FKNominalNodeCfg, *, home_joint_pos: Ref) -> None:
        self.home_joint_pos = home_joint_pos
        kinematics, _ = self.profile.get_kinematics(self.info.num_envs, self.info.device)
        self._mimic_expansion = mimic_expansion(self.profile, kinematics, self.info.device)
        for i in range(len(self.profile.cfg.arm_configs)):
            setattr(self, f"arm_{i}_nominal_pos", OutTensor())

    def compute(self) -> None:
        from fabrics_sim.taskmaps.robot_frame_origins_taskmap import RobotKinematics

        q = self.home_joint_pos
        device = self.info.device
        kinematics, joint_indices = self.profile.get_kinematics(q.shape[0], device)
        q = _to_kinematics_joints(q, joint_indices, self._mimic_expansion, None, velocity=False)
        link_transforms, _ = RobotKinematics.apply(q, kinematics)
        for i, arm_cfg in enumerate(self.profile.cfg.arm_configs):
            idx = torch.tensor(
                [kinematics.get_link_index(n) for n in arm_cfg.fk_body_names["primary"]],
                device=device,
            )
            setattr(
                self,
                f"arm_{i}_nominal_pos",
                link_transforms[:, idx, :3].reshape(q.shape[0], len(idx) * 3),
            )


@dataclass(kw_only=True)
class FKNominalNodeCfg(NodeCfg):
    class_type = FKNominalNode


def _link_indices(kinematics, link_names: tuple[str, ...], who: str, device) -> torch.Tensor:
    """The kinematics indices of ``link_names``; an unknown name is refused
    naming the kinematic model's links (``Kinematics.get_link_index`` is a
    bare dict lookup)."""
    unknown = [n for n in link_names if n not in kinematics.link_index_map]
    if unknown:
        raise ValueError(
            f"{who}: unknown link name(s) {unknown}; the profile's kinematic model "
            f"(its USD, else its URDF) has "
            f"{list(kinematics.link_names)}"
        )
    return torch.tensor([kinematics.get_link_index(n) for n in link_names], device=device)


class FKBodyPoseNode(ComputeNode):
    """q → the pose of the kinematic model's links by name: ``pos`` ``(N, F, 3)``
    and ``quat`` ``(N, F, 4)`` xyzw, in ``cfg.link_names`` order. Its own FK,
    because the links it serves (fingertip elastomers, a wrist frame) need not
    be FK bodies of the profile; an unknown name is refused at construction
    with the model's link names."""

    def __init__(self, cfg: FKBodyPoseNodeCfg, *, joint_pos: Ref) -> None:
        self.joint_pos = joint_pos
        device = self.info.device
        self._kinematics, self._joint_indices = self.profile.get_kinematics(
            self.info.num_envs, device
        )
        self._mimic_expansion, self._q_kin = _kinematics_input(
            self.profile, self._kinematics, self._joint_indices, self.info.num_envs, device
        )
        self._indices = _link_indices(self._kinematics, cfg.link_names, "FKBodyPoseNode", device)
        self.pos = OutTensor()
        self.quat = OutTensor()

    def compute(self) -> None:
        from fabrics_sim.taskmaps.robot_frame_origins_taskmap import RobotKinematics

        q = _to_kinematics_joints(
            self.joint_pos, self._joint_indices, self._mimic_expansion, self._q_kin, velocity=False
        )
        link_transforms, _ = RobotKinematics.apply(q, self._kinematics)
        selected = link_transforms[:, self._indices]  # a copy (module docstring)
        self.pos = selected[..., :3]
        self.quat = selected[..., 3:7]


@dataclass(kw_only=True)
class FKBodyPoseNodeCfg(NodeCfg):
    class_type = FKBodyPoseNode
    link_names: tuple[str, ...]  # kinematic-model link names, in output order

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.link_names:
            raise ValueError("FKBodyPoseNodeCfg: link_names must name at least one link")


class PalmPoseFromFKNode(ComputeNode):
    """The action-fabric block's cortex feedback under cspace (its plans
    publish no commanded orientation): measured palm position ++ the MEASURED orientation
    of the fabric's palm control frame as Euler ZYX. The position is the palm
    FK body's at ``cfg.palm_index``, read from the FK output ``PalmPoseNode``
    reads, so both modes publish one position. The orientation is
    ``cfg.control_frame``'s — the robot config's first palm control point
    (``r_palm_ctrl`` on Kuka-Allegro and Rizon-Sharpa), the frame the
    fabric's own palm pose and the pose_pca palm targets are expressed in;
    the palm FK body's rotation is a fixed offset away from it in the
    kinematic model. Its own
    FK on the measured joint state, because the control frame is not an FK
    body of the profile; an unknown frame is refused at construction.
    ``PalmPoseNode`` is the pose_pca twin."""

    def __init__(self, cfg: PalmPoseFromFKNodeCfg, *, fk_pos: Ref, joint_pos: Ref) -> None:
        self.fk_pos = fk_pos  # (N, primary*3), the palm at cfg.palm_index
        self.joint_pos = joint_pos  # (N, dof), the measured joint state
        device = self.info.device
        self._kinematics, self._joint_indices = self.profile.get_kinematics(
            self.info.num_envs, device
        )
        self._mimic_expansion, self._q_kin = _kinematics_input(
            self.profile, self._kinematics, self._joint_indices, self.info.num_envs, device
        )
        self._control = _link_indices(
            self._kinematics, (cfg.control_frame,), "PalmPoseFromFKNode", device
        )
        self._palm = slice(3 * cfg.palm_index, 3 * cfg.palm_index + 3)
        # declared: training never reads it, the plan export records its shape
        self.palm_pose = OutTensor(shape=(self.info.num_envs, 6), dtype=torch.float32)

    def compute(self) -> None:
        from fabrics_sim.taskmaps.robot_frame_origins_taskmap import RobotKinematics

        q = _to_kinematics_joints(
            self.joint_pos, self._joint_indices, self._mimic_expansion, self._q_kin, velocity=False
        )
        link_transforms, _ = RobotKinematics.apply(q, self._kinematics)
        control_quat = link_transforms[:, self._control, 3:7][:, 0]  # a copy (module docstring)
        self.palm_pose = torch.cat(
            [self.fk_pos[:, self._palm], quat_xyzw_to_euler_zyx(control_quat)], dim=-1
        )


@dataclass(kw_only=True)
class PalmPoseFromFKNodeCfg(NodeCfg):
    class_type = PalmPoseFromFKNode
    palm_index: int  # the palm's index in the primary FK list
    control_frame: str  # the fabric's palm control frame, a kinematic-model link


class ConstantsNode(ComputeNode):
    """Home config, per-arm nominal joint positions, active-arm one-hot,
    and (optionally) a fixed object goal. No inputs — computes once."""

    def __init__(self, cfg: ConstantsNodeCfg) -> None:
        self.home_joint_pos = OutTensor()
        for i in range(self.profile.num_arms):
            setattr(self, f"arm_{i}_nominal_joint_pos", OutTensor())
        self.active_arm_one_hot = OutTensor()
        if cfg.produce_object_goal:
            self.object_goal = OutTensor()

    def compute(self) -> None:
        cfg = self.cfg
        profile = self.profile
        num_envs = self.info.num_envs
        device = self.info.device

        home = torch.tensor(list(profile.cfg.home_position), dtype=torch.float32, device=device)
        self.home_joint_pos = home.unsqueeze(0).expand(num_envs, -1)
        for i in range(profile.num_arms):
            arm_cfg = profile.get_arm_config(i)
            setattr(
                self,
                f"arm_{i}_nominal_joint_pos",
                home[arm_cfg.joint_slice].unsqueeze(0).expand(num_envs, -1),
            )

        # One column per spawn side (``ARM_SPAWN_SIDE``), 1.0 at the arm each env drives.
        arms = torch.tensor(env_arm_index(profile.active_arms, num_envs), device=device)
        one_hot = torch.zeros(num_envs, len(ARM_SPAWN_SIDE), device=device)
        one_hot[torch.arange(num_envs, device=device), arms] = 1.0
        self.active_arm_one_hot = one_hot

        if cfg.produce_object_goal:
            goal = torch.tensor(cfg.object_goal, dtype=torch.float32, device=device)
            self.object_goal = goal.unsqueeze(0).expand(num_envs, -1)


@dataclass(kw_only=True)
class ConstantsNodeCfg(NodeCfg):
    class_type = ConstantsNode
    produce_object_goal: bool = False  # publish the fixed object_goal tensor when the task needs it
    object_goal: tuple[float, float, float] | None = None  # required when produced

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.produce_object_goal:
            require_cfg(self, "object_goal")
