"""Small, latest-wins debug stream helpers used by the Viser deployment view."""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from dextrah.fabric.world import FabricCollisionDebugState, FabricWorld

COLLISION_FRAME_WIDTH = 10
_SPHERE_ROW = 0.0
_OBSTACLE_ROW = 1.0
# The sim plant's object pose for the observer, one env: env-relative with the robot base
# height subtracted (the frame of the policy's object prediction), rotation XYZW.
TRUTH_FRAME = "viser_object_truth"
TRUTH_FRAME_SPEC: dict[str, tuple[tuple[int, ...], torch.dtype]] = {
    "position": ((1, 3), torch.float32),
    "rotation_xyzw": ((1, 4), torch.float32),
}


@dataclass
class PublishRateGate:
    """Monotonic, drift-free rate gate for optional debug publishers."""

    rate_hz: float
    _next_publish: float = 0.0

    def __post_init__(self) -> None:
        self.validate_rate(self.rate_hz)

    @staticmethod
    def validate_rate(rate_hz: float) -> None:
        """Validate the publication rate at parser and construction boundaries."""
        if rate_hz <= 0.0:
            raise ValueError(f"Publish rate must be positive, got {rate_hz}")

    def ready(self, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        if now < self._next_publish:
            return False
        period = 1.0 / self.rate_hz
        self._next_publish = max(self._next_publish + period, now + period)
        return True


def _validate_environment_index(num_envs: int, environment_index: int) -> None:
    if num_envs <= 0:
        raise ValueError(f"Number of environments must be positive, got {num_envs}")
    if not 0 <= environment_index < num_envs:
        raise IndexError(f"Environment index {environment_index} is outside [0, {num_envs - 1}]")


def select_policy_stereo_environment(
    stereo: torch.Tensor,
    environment_index: int,
) -> torch.Tensor:
    """Select one environment from an atomic batched stereo policy tensor."""
    if stereo.ndim == 4:
        if stereo.shape[0] != 2:
            raise ValueError(
                f"Single-environment stereo must have shape (2, C, H, W), got {tuple(stereo.shape)}"
            )
        _validate_environment_index(1, environment_index)
        return stereo
    if stereo.ndim != 5 or stereo.shape[1] != 2:
        raise ValueError(
            f"Batched stereo must have shape (N, 2, C, H, W), got {tuple(stereo.shape)}"
        )
    _validate_environment_index(stereo.shape[0], environment_index)
    return stereo[environment_index]


def select_fabric_world_environment(
    world: FabricWorld,
    num_envs: int,
    environment_index: int,
) -> FabricWorld:
    """Return shared obstacles and one environment's per-environment obstacles."""
    _validate_environment_index(num_envs, environment_index)
    selected: FabricWorld = {}
    for name, obstacle in world.items():
        obstacle_environment = obstacle["env_index"]
        if obstacle_environment == "all":
            selected[name] = dict(obstacle)
            continue
        obstacle_environment = int(obstacle_environment)
        if not 0 <= obstacle_environment < num_envs:
            raise ValueError(
                f"Fabric obstacle {name!r} references environment {obstacle_environment}, "
                f"but the valid range is [0, {num_envs - 1}]"
            )
        if obstacle_environment != environment_index:
            continue
        selected_name = "table_0" if name == f"table_{environment_index}" else name
        selected[selected_name] = {**obstacle, "env_index": 0}
    return selected


def pack_collision_debug_frame(state: FabricCollisionDebugState) -> torch.Tensor:
    """Pack sphere state and camera-obstacle poses into one atomic tensor.

    Rows have a fixed width of ten. Sphere rows contain
    ``[0, index, xyz, radius, signed_distance, engage_depth, 0, 0]``;
    obstacle rows contain ``[1, index, xyz, quat_xyzw, 0]``. Obstacle indices
    follow sorted obstacle name order from the Fabric node configuration.
    """
    positions = state["sphere_positions"].reshape(-1, 3)
    signed_distances = state["signed_distances"].reshape(-1)
    radii = state["sphere_radii"].reshape(-1)
    if positions.shape[0] % radii.shape[0] != 0:
        raise ValueError("Collision sphere position count is incompatible with radii")
    radii = radii.repeat(positions.shape[0] // radii.shape[0])
    if signed_distances.numel() != positions.shape[0]:
        raise ValueError("Collision signed-distance count does not match sphere positions")

    frame = positions.new_zeros((positions.shape[0], COLLISION_FRAME_WIDTH))
    frame[:, 0] = _SPHERE_ROW
    frame[:, 1] = torch.arange(positions.shape[0], device=positions.device)
    frame[:, 2:5] = positions
    frame[:, 5] = radii
    frame[:, 6] = signed_distances
    frame[:, 7] = float(state["engage_depth"])

    obstacle_rows = []
    for obstacle_index, (_, transforms) in enumerate(sorted(state["obstacle_transforms"].items())):
        transforms = transforms.reshape(-1, 7).to(device=positions.device, dtype=positions.dtype)
        rows = positions.new_zeros((transforms.shape[0], COLLISION_FRAME_WIDTH))
        rows[:, 0] = _OBSTACLE_ROW
        rows[:, 1] = obstacle_index
        rows[:, 2:9] = transforms
        obstacle_rows.append(rows)
    if obstacle_rows:
        frame = torch.cat((frame, *obstacle_rows), dim=0)
    return frame


def unpack_collision_debug_frame(
    frame: torch.Tensor,
    obstacle_names: tuple[str, ...] = (),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, dict[str, torch.Tensor]]:
    """Unpack and validate a collision debug frame."""
    frame = frame.detach().cpu()
    if frame.ndim != 2 or frame.shape[1] != COLLISION_FRAME_WIDTH:
        raise ValueError(
            f"Collision frame must have shape (N, {COLLISION_FRAME_WIDTH}), "
            f"got {tuple(frame.shape)}"
        )
    sphere_rows = frame[frame[:, 0] == _SPHERE_ROW]
    if sphere_rows.shape[0] == 0:
        raise ValueError("Collision frame contains no sphere rows")
    engage_depth = float(sphere_rows[0, 7].item())

    obstacle_transforms: dict[str, torch.Tensor] = {}
    obstacle_rows = frame[frame[:, 0] == _OBSTACLE_ROW]
    for row in obstacle_rows:
        index = int(row[1].item())
        if index >= len(obstacle_names):
            raise ValueError(f"Collision frame references unknown obstacle index {index}")
        obstacle_transforms[obstacle_names[index]] = row[2:9].reshape(1, 7)
    return (
        sphere_rows[:, 2:5],
        sphere_rows[:, 5],
        sphere_rows[:, 6],
        engage_depth,
        obstacle_transforms,
    )


def collision_sphere_colors(
    signed_distances: torch.Tensor,
    engage_depth: float,
) -> torch.Tensor:
    """Return the IsaacLab collision visualizer's green/amber/red RGB colors."""
    colors = torch.tensor(
        ((26, 230, 51), (255, 191, 13), (255, 13, 13)),
        dtype=torch.uint8,
        device=signed_distances.device,
    )
    indices = torch.zeros_like(signed_distances, dtype=torch.long)
    indices[signed_distances <= engage_depth] = 1
    indices[signed_distances <= 0.0] = 2
    return colors[indices]


def collision_sphere_opacities(
    signed_distances: torch.Tensor,
    engage_depth: float,
) -> torch.Tensor:
    """Return the IsaacLab collision visualizer's per-state sphere alpha."""
    opacities = torch.tensor(
        (0.16, 0.22, 0.30), dtype=torch.float32, device=signed_distances.device
    )
    indices = torch.zeros_like(signed_distances, dtype=torch.long)
    indices[signed_distances <= engage_depth] = 1
    indices[signed_distances <= 0.0] = 2
    return opacities[indices]


def policy_stereo_to_rgb(stereo: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert exact BCHW policy inputs into display-only HWC uint8 images."""
    if stereo.ndim != 4 or stereo.shape[0] != 2 or stereo.shape[1] != 3:
        raise ValueError(f"Expected stereo shape (2, 3, H, W), got {tuple(stereo.shape)}")
    rgb = stereo.detach().cpu().clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8)
    rgb = rgb.permute(0, 2, 3, 1).contiguous()
    return rgb[0], rgb[1]


def pack_policy_viser_frame(
    joint_pos_noisy: torch.Tensor,
    policy_stereo: torch.Tensor,
    prediction: torch.Tensor | None,
    tactile: torch.Tensor | None,
    *,
    num_joints: int,
    iteration: int,
    policy_active: bool,
) -> dict[str, torch.Tensor]:
    """Bundle one synchronized deployment visualization frame.

    Joint positions and camera inputs remain live in manual mode. The
    ``policy_active`` flag tells the observer whether the bundled auxiliary
    prediction came from this frame or is merely the policy driver's held
    buffer. A policy without an object-position head sends no ``prediction``
    field, the way a policy without tactile sensing sends no ``tactile``.
    """
    if joint_pos_noisy.ndim != 2 or joint_pos_noisy.shape[1] < num_joints:
        raise ValueError(
            "joint_pos_noisy must have shape "
            f"(N, >= {num_joints}), got {tuple(joint_pos_noisy.shape)}"
        )
    if policy_stereo.ndim != 4 or policy_stereo.shape[:2] != (2, 3):
        raise ValueError(
            f"policy_stereo must have shape (2, 3, H, W), got {tuple(policy_stereo.shape)}"
        )
    if prediction is not None:
        if prediction.ndim != 2 or prediction.shape[1] != 3:
            raise ValueError(f"prediction must have shape (N, 3), got {tuple(prediction.shape)}")
        if prediction.shape[0] != joint_pos_noisy.shape[0]:
            raise ValueError(
                "prediction batch must match joint_pos_noisy batch: "
                f"{prediction.shape[0]} != {joint_pos_noisy.shape[0]}"
            )
    if tactile is not None:
        if tactile.ndim != 4:
            raise ValueError(
                f"tactile must have shape (N, fingertips, H, W), got {tuple(tactile.shape)}"
            )
        if tactile.shape[0] != joint_pos_noisy.shape[0]:
            raise ValueError(
                "tactile batch must match joint_pos_noisy batch: "
                f"{tactile.shape[0]} != {joint_pos_noisy.shape[0]}"
            )
    frame = {
        "robot_q": joint_pos_noisy[:, :num_joints],
        "policy_stereo": policy_stereo,
        "iteration": torch.tensor([iteration], dtype=torch.int64, device=joint_pos_noisy.device),
        "policy_active": torch.tensor(
            [policy_active], dtype=torch.bool, device=joint_pos_noisy.device
        ),
    }
    if prediction is not None:
        frame["prediction"] = prediction
    if tactile is not None:
        frame["tactile"] = tactile
    return frame
