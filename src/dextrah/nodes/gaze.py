"""The policy's gaze: its share of the action, the software gaze that action moves, and the
teacher's label for it.

The split and the gaze are deployable. A robot that foveates a fixed camera's image in
software runs them as training does, so the gaze its sampler reads is the gaze the policy
observed. The teacher reads the target's true position and exists in training only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from dex_tensors.engine import NodeCfg, OutTensor, Ref

from dextrah.geometry.transforms import quat_apply_xyzw, quat_conj_xyzw
from dextrah.program.bases import ComputeNode, PrivilegedNode, ProgressiveComputeNode
from dextrah.sensors.foveated import FisheyeCalibration

if TYPE_CHECKING:
    from dextrah.envs.dex_program_env import DexProgramEnv

GAZE_ACTION_DIM = 2
"""The gaze's share of the action, its trailing part: (tilt, pan)."""


class GazeActionSplitNode(ComputeNode):
    """Split the policy's action into the robot's leading part and the trailing gaze part."""

    def __init__(self, cfg: GazeActionSplitNodeCfg, *, action: Ref) -> None:
        self.action = action
        self.robot_action = OutTensor()
        self.gaze_action = OutTensor()

    def compute(self) -> None:
        action = self.action
        self.robot_action = action[:, : self.cfg.robot_action_dim]
        self.gaze_action = action[:, self.cfg.robot_action_dim :]


@dataclass(kw_only=True)
class GazeActionSplitNodeCfg(NodeCfg):
    class_type = GazeActionSplitNode
    robot_action_dim: int


class SoftwareGazeNode(ProgressiveComputeNode):
    """A gaze that moves by bounded steps, as ``isaaclab_fovi``'s software gaze action does.

    The gaze is (tilt, pan) in field radii, measured from the camera's optical axis: up and
    left are positive. Each step adds the action, clamped to [-1, 1] per coordinate, times
    ``step_size``, then scales the gaze back onto the circle of radius ``gaze_limit`` if it left
    it. A reset puts the gaze on the optical axis, at rest.

    Outputs: ``gaze`` (num_envs, 2) [field radii], ``gaze_velocity`` (num_envs, 2) [field
    radii / s], ``gaze_state`` (num_envs, 4), the two side by side, and ``gaze_angles_deg``
    (num_envs, 2) [deg], which the foveated camera takes.
    """

    def __init__(self, cfg: SoftwareGazeNodeCfg, *, gaze_action: Ref) -> None:
        self.gaze_action = gaze_action
        self.gaze = OutTensor()
        self.gaze_velocity = OutTensor()
        self.gaze_state = OutTensor()
        self.gaze_angles_deg = OutTensor()
        self._allocated = False

    def _publish(self, gaze: torch.Tensor, velocity: torch.Tensor) -> None:
        self.gaze = gaze
        self.gaze_velocity = velocity
        self.gaze_state = torch.cat((gaze, velocity), dim=-1)
        self.gaze_angles_deg = gaze * self.cfg.field_radius_deg

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if not self._allocated or env_ids is None:
            zeros = torch.zeros(self.info.num_envs, GAZE_ACTION_DIM, device=self.info.device)
            self._publish(zeros, zeros.clone())
            self._allocated = True
            return
        gaze, velocity = self.gaze.clone(), self.gaze_velocity.clone()
        gaze[env_ids] = 0.0
        velocity[env_ids] = 0.0
        self._publish(gaze, velocity)

    def step(self) -> None:
        cfg = self.cfg
        previous = self.gaze
        moved = previous + self.gaze_action.clamp(-1.0, 1.0) * cfg.step_size
        radius = moved.norm(dim=-1, keepdim=True)
        current = moved * (cfg.gaze_limit / radius.clamp_min(cfg.gaze_limit))
        self._publish(current, (current - previous) / cfg.step_dt)


def gaze_toward(direction: torch.Tensor, field_radius_deg: float) -> torch.Tensor:
    """The gaze that looks along a direction given in the camera's optical frame.

    Args:
        direction: Directions (x right, y down, z forward), any length, shape (..., 3).
        field_radius_deg: Half the retina's field of view [deg].

    Returns:
        (tilt, pan) in field radii, up and left positive, shape (..., 2).
    """
    x, y, z = direction.unbind(dim=-1)
    tilt = -torch.atan2(y, torch.hypot(x, z))
    pan = -torch.atan2(x, z)
    return torch.rad2deg(torch.stack((tilt, pan), dim=-1)) / field_radius_deg


class GazeTeacherNode(PrivilegedNode):
    """The gaze action that turns the retina toward a target point, as a label for the policy.

    The label is the action that would move the current gaze onto the target in one step,
    clamped to [-1, 1] per coordinate. It is valid when the fixed lens sees the target and
    the gaze that looks at it is within ``gaze_limit``; an invalid label is zero.

    Inputs: ``target_pos`` (num_envs, 3) [m], world frame; ``camera_transform``
    (num_envs, 7), the ungazed optical frame's world position and orientation (x, y, z, w);
    ``gaze_angles_deg`` (num_envs, 2) [deg], the gaze as the camera takes it, so the label
    is from the gaze the image was sampled at wherever the camera gets one. Outputs:
    ``gaze_teacher_action`` (num_envs, 2) and ``gaze_teacher_valid`` (num_envs, 1), 1.0
    where the label is valid.
    """

    def __init__(
        self,
        cfg: GazeTeacherNodeCfg,
        env: DexProgramEnv,
        *,
        target_pos: Ref,
        camera_transform: Ref,
        gaze_angles_deg: Ref,
    ) -> None:
        from fovi.sensing.projection import CameraModel

        self.target_pos = target_pos
        self.camera_transform = camera_transform
        self.gaze_angles_deg = gaze_angles_deg
        self.gaze_teacher_action = OutTensor()
        self.gaze_teacher_valid = OutTensor()
        self._camera = CameraModel.from_config(cfg.camera_model)

    def compute(self) -> None:
        cfg = self.cfg
        transform = self.camera_transform
        direction = quat_apply_xyzw(
            quat_conj_xyzw(transform[:, 3:]), self.target_pos - transform[:, :3]
        )
        desired = gaze_toward(direction, cfg.field_radius_deg)
        _, visible = self._camera.project(direction)
        valid = visible & (desired.norm(dim=-1) <= cfg.gaze_limit)
        gaze = self.gaze_angles_deg / cfg.field_radius_deg
        action = ((desired - gaze) / cfg.step_size).clamp(-1.0, 1.0)
        self.gaze_teacher_action = action * valid[:, None]
        self.gaze_teacher_valid = valid[:, None].float()


@dataclass(kw_only=True)
class GazeTeacherNodeCfg(NodeCfg):
    class_type = GazeTeacherNode
    camera_model: FisheyeCalibration  # the fixed lens, which decides what is visible
    field_radius_deg: float  # half the retina's field of view [deg]
    # The gaze's step per unit action and its largest distance from the optical axis, in
    # field radii: the values the gaze node moves by.
    step_size: float
    gaze_limit: float

    def __post_init__(self) -> None:
        super().__post_init__()
        for name in ("field_radius_deg", "step_size", "gaze_limit"):
            if not getattr(self, name) > 0.0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}.")


@dataclass(kw_only=True)
class SoftwareGazeNodeCfg(NodeCfg):
    class_type = SoftwareGazeNode
    # Change of each gaze coordinate per step at an action of 1, and the largest distance of
    # the gaze from the optical axis, both in field radii.
    step_size: float
    gaze_limit: float
    step_dt: float  # the policy period [s]
    field_radius_deg: float  # half the retina's field of view [deg]

    def __post_init__(self) -> None:
        super().__post_init__()
        for name in ("step_size", "gaze_limit", "step_dt", "field_radius_deg"):
            if not getattr(self, name) > 0.0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}.")
