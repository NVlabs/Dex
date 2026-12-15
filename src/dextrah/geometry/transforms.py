"""The team's one copy of its rotation and pose math, shared by the rest-pose bank
(``assets/``), the program package and the program deploy launcher: callers import these
helpers and never define their own, so two copies cannot disagree on a convention
(``tests/program/test_program_math_helpers.py`` holds the program package to that).

Quaternions are xyzw (Isaac Lab 3.0) and every helper's name carries its convention; a
4x4 transform helper with no quaternion in its signature carries none. The product and the
vector rotation are pinned against Isaac Lab's in ``tests/program/test_keypoint_nodes.py``.
Everything is torch only — Isaac Lab does not exist on the robot — except the 4x4
transform helpers, numpy with scipy imported at call time, which run at construction.
"""

from __future__ import annotations

import math

import numpy as np
import torch

__all__ = [
    "EULER_POLE_EPS",
    "base_to_env_pose_xyzw",
    "compose_transforms",
    "identity_quat_xyzw",
    "pose_xyzw_from_transform",
    "quat_angle_xyzw",
    "quat_apply_xyzw",
    "quat_conj_xyzw",
    "quat_mul_xyzw",
    "quat_xyzw_from_axis_angle",
    "quat_xyzw_to_euler_zyx",
    "quat_xyzw_to_rot6d",
    "quat_xyzw_to_rotmat",
    "rpy_to_quat_xyzw",
    "so3_compose_xyzw",
    "transform_from_pose_xyzw",
]


def quat_apply_xyzw(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate vectors ``v`` (..., 3) by quaternions ``q`` (..., 4, xyzw)."""
    w = q[..., 3:4]
    xyz = q[..., :3]
    t = 2.0 * torch.linalg.cross(xyz, v, dim=-1)
    return v + w * t + torch.linalg.cross(xyz, t, dim=-1)


def quat_mul_xyzw(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Compose rotations (xyzw): ``quat_apply_xyzw(quat_mul_xyzw(q1, q2), v) ==
    quat_apply_xyzw(q1, quat_apply_xyzw(q2, v))`` — q1 applied AFTER q2."""
    v1, w1 = q1[..., :3], q1[..., 3:4]
    v2, w2 = q2[..., :3], q2[..., 3:4]
    w = w1 * w2 - (v1 * v2).sum(dim=-1, keepdim=True)
    v = w1 * v2 + w2 * v1 + torch.linalg.cross(v1, v2, dim=-1)
    return torch.cat([v, w], dim=-1)


def identity_quat_xyzw(num_envs: int, device: str) -> torch.Tensor:
    quat = torch.zeros(num_envs, 4, device=device)
    quat[:, 3] = 1.0  # XYZW identity (Isaac Lab 3.0)
    return quat


def quat_conj_xyzw(q: torch.Tensor) -> torch.Tensor:
    """Inverse of unit xyzw quaternions."""
    return torch.cat([-q[..., :3], q[..., 3:4]], dim=-1)


def quat_angle_xyzw(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Rotation angle (rad) between unit xyzw quaternions ``a`` and ``b``
    (sign-invariant, in [0, pi])."""
    dot = (a * b).sum(-1).abs().clamp(max=1.0)
    return 2.0 * torch.acos(dot)


def quat_xyzw_from_axis_angle(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Unit ``axis`` (..., 3) + ``angle`` (...,) radians → xyzw."""
    half = angle.unsqueeze(-1) * 0.5
    return torch.cat([axis * torch.sin(half), torch.cos(half)], dim=-1)


def so3_compose_xyzw(
    q: torch.Tensor,
    bias_axis: torch.Tensor,
    bias_angle: torch.Tensor,
    jitter_axis: torch.Tensor,
    jitter_angle: torch.Tensor,
) -> torch.Tensor:
    """``exp(jitter) ⊗ exp(bias) ⊗ q`` for xyzw ``q`` (..., 4), unit axes (..., 3) and
    angles (...,) radians (``quat_mul_xyzw`` order: the left factor applies after): the bias
    rotation, then the jitter, both about axes fixed in the frame ``q`` maps into."""
    bias = quat_xyzw_from_axis_angle(bias_axis, bias_angle)
    jitter = quat_xyzw_from_axis_angle(jitter_axis, jitter_angle)
    return quat_mul_xyzw(jitter, quat_mul_xyzw(bias, q))


def base_to_env_pose_xyzw(
    pos: torch.Tensor, quat_xyzw: torch.Tensor, base_pos: torch.Tensor, base_quat_xyzw: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A pose in the robot base frame expressed in the env-local frame (``base ∘ pose``),
    the profile's base pose given in env-local coordinates; ``pos`` (..., 3) and ``quat_xyzw``
    (..., 4) may be batched, the base is one pose. Exact for an identity base rotation (every
    camera cell): the quaternion product and rotation by (0, 0, 0, 1) add only zeros."""
    base_quat_xyzw = base_quat_xyzw.expand_as(quat_xyzw)
    return quat_apply_xyzw(base_quat_xyzw, pos) + base_pos, quat_mul_xyzw(base_quat_xyzw, quat_xyzw)


def rpy_to_quat_xyzw(roll: torch.Tensor, pitch: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Intrinsic roll (X) → pitch (Y) → yaw (Z) composed into an xyzw quaternion."""
    cr, sr = torch.cos(roll * 0.5), torch.sin(roll * 0.5)
    cp, sp = torch.cos(pitch * 0.5), torch.sin(pitch * 0.5)
    cy, sy = torch.cos(yaw * 0.5), torch.sin(yaw * 0.5)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return torch.stack([x, y, z, w], dim=-1)


def quat_xyzw_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """(N, 4) xyzw quaternions → (N, 3, 3) rotation matrices."""
    x, y, z, w = q.unbind(-1)
    two = 2.0
    r00 = 1 - two * (y * y + z * z)
    r01 = two * (x * y - z * w)
    r02 = two * (x * z + y * w)
    r10 = two * (x * y + z * w)
    r11 = 1 - two * (x * x + z * z)
    r12 = two * (y * z - x * w)
    r20 = two * (x * z - y * w)
    r21 = two * (y * z + x * w)
    r22 = 1 - two * (x * x + y * y)
    return torch.stack(
        [
            torch.stack([r00, r01, r02], dim=-1),
            torch.stack([r10, r11, r12], dim=-1),
            torch.stack([r20, r21, r22], dim=-1),
        ],
        dim=-2,
    )


def quat_xyzw_to_rot6d(quat: torch.Tensor) -> torch.Tensor:
    """Normalize XYZW quaternions and concatenate their first two rotation columns."""
    quat = torch.nn.functional.normalize(quat, dim=-1)
    x, y, z, w = quat.unbind(dim=-1)
    col0 = torch.stack(
        (
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y + z * w),
            2.0 * (x * z - y * w),
        ),
        dim=-1,
    )
    col1 = torch.stack(
        (
            2.0 * (x * y - z * w),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z + x * w),
        ),
        dim=-1,
    )
    return torch.cat((col0, col1), dim=-1)


# The Euler pole band: ``1 - |sin pitch| < EULER_POLE_EPS`` takes the singular branch of
# ``quat_xyzw_to_euler_zyx``. The band has to swallow float32's rounding of an exact pole
# (|R20| computes as low as 1 - 1.8e-7 for a generic yaw/roll) and narrows only as sqrt(EPS):
# 1e-6 is ±sqrt(2e-6) ≈ 1.41e-3 rad (0.081°) of pitch about each pole, ~10^4 above rounding,
# the edge itself blurred a few percent by the float32 rounding of the test. Inside the band
# the regular formula still resolves yaw and roll (its atan2 arguments are O(cos pitch), down to
# ~1.4e-3 at the edge — not rounding noise), so the branch replaces a still-usable triple there:
# the components jump (roll folds into yaw) and the rebuilt rotation is off the true one by the
# dropped Ry(δ), δ = π/2 - |pitch| — at most the band's half-width, ~1.4e-3 rad (0.08°).
EULER_POLE_EPS = 1e-6


def quat_xyzw_to_euler_zyx(q: torch.Tensor) -> torch.Tensor:
    """``(…, 4)`` xyzw unit quaternions → ``(…, 3)`` Euler ZYX ``(z, y, x)``
    in fabrics-sim's ``matrix_to_euler`` convention (``z = atan2(R10, R00)``,
    ``y = asin(-R20)``, ``x = atan2(R21, R22)``), in pure torch so it stays
    on the captured policy path; ``asin``'s argument is clamped so rounding
    past ±1 cannot produce NaN. Pinned to fabrics-sim by test off the pitch
    poles. At an exact pole ``R00``, ``R10``, ``R21`` and ``R22`` all vanish
    and the oracle's formula loses the rotation — ``atan2(0, 0)`` twice reads
    as ``(0, ±π/2, 0)`` whatever the yaw and roll were — so inside the pole
    band (``|R20|`` within ``EULER_POLE_EPS`` of 1) a device-side branch
    (``torch.where``, no host sync) pins pitch to exactly ±π/2, roll to 0 and
    reads the combined yaw/roll angle ``atan2(-R01, R11)`` as yaw, which
    rebuilds the rotation as ``Rz(yaw) · Ry(±π/2)``: exact at the pole and,
    anywhere else inside the band, off the true rotation by the dropped
    ``Ry(π/2 - |pitch|)`` — at most the band's half-width, ~1.4e-3 rad
    (0.08°) — with the triple's components replaced, not just at the
    singular pose. Outside the band the output is the oracle's formula bit
    for bit; fabrics-sim keeps its own behaviour."""
    x, y, z, w = q.unbind(-1)
    r00 = 1 - 2 * (y * y + z * z)
    r01 = 2 * (x * y - w * z)
    r10 = 2 * (x * y + w * z)
    r11 = 1 - 2 * (x * x + z * z)
    r20 = 2 * (x * z - w * y)
    r21 = 2 * (y * z + w * x)
    r22 = 1 - 2 * (x * x + y * y)
    sin_pitch = torch.clamp(-r20, -1.0, 1.0)
    at_pole = sin_pitch.abs() > 1.0 - EULER_POLE_EPS
    yaw = torch.where(at_pole, torch.atan2(-r01, r11), torch.atan2(r10, r00))
    pitch = torch.where(at_pole, sin_pitch.sign() * (math.pi / 2), torch.asin(sin_pitch))
    roll = torch.where(at_pole, torch.zeros_like(r21), torch.atan2(r21, r22))
    return torch.stack([yaw, pitch, roll], dim=-1)


def transform_from_pose_xyzw(
    position: tuple[float, float, float], quat_xyzw: tuple[float, float, float, float]
) -> np.ndarray:
    """Build a 4x4 transform from XYZ position and XYZW quaternion."""
    from scipy.spatial.transform import Rotation as R

    transform = np.eye(4)
    transform[:3, :3] = R.from_quat(np.asarray(quat_xyzw)).as_matrix()
    transform[:3, 3] = np.asarray(position)
    return transform


def pose_xyzw_from_transform(transform: np.ndarray) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return XYZ position and XYZW quaternion from a 4x4 transform."""
    from scipy.spatial.transform import Rotation as R

    return (
        tuple(float(v) for v in transform[:3, 3]),
        tuple(float(v) for v in R.from_matrix(transform[:3, :3]).as_quat()),
    )


def compose_transforms(
    left_transform: np.ndarray, right_in_left: tuple[float, ...] | np.ndarray
) -> np.ndarray:
    """``left_transform @ right_in_left`` (batched 4x4 stacks broadcast), e.g. a stereo
    pair's right-eye world transform; ``right_in_left`` may be a flat row-major 16-tuple."""
    right_transform = np.asarray(right_in_left)
    if right_transform.ndim == 1:
        right_transform = right_transform.reshape(4, 4)
    return np.matmul(np.asarray(left_transform), right_transform)
