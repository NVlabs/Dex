"""Fixed and annealed task parameters.

- ``StaticParameterNode`` and ``ADRValueProviderNode`` are deployable:
  the dicts arrive via cfg instead of ``env.cfg`` reads. Their scalars
  live on ``info.device`` (0-d float32) and ADR interpolation runs on
  device — no host sync at reset.
- ``NoiseParameterNode``'s RNG draw order is load-bearing: a test pins
  it, since reordering changes every seeded run's noise.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from dex_tensors.engine import NodeCfg, OutTensor, Ref

from dextrah.program.bases import (
    IdempotentComputeNode,
    IdempotentPrivilegedNode,
    ProgressivePrivilegedNode,
)

if TYPE_CHECKING:
    from dextrah.envs.dex_program_env import DexProgramEnv


class StaticParameterNode(IdempotentComputeNode):
    """Held scalars from cfg.static_params_dict, flattened to attributes
    (``static.object_to_goal_weight``). Deployable: the dict travels in the
    cfg, not env.cfg."""

    def __init__(self, cfg: StaticParameterNodeCfg) -> None:
        self._values = {}  # name -> 0-d float32 tensor on info.device
        for category, params in cfg.static_params_dict.items():
            for name, value in params.items():
                self._values[name] = torch.tensor(
                    float(value), dtype=torch.float32, device=self.info.device
                )
                setattr(self, name, OutTensor())

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        for name, value in self._values.items():
            setattr(self, name, value)


@dataclass(kw_only=True)
class StaticParameterNodeCfg(NodeCfg):
    class_type = StaticParameterNode
    static_params_dict: dict[str, dict[str, float]]  # group -> parameter -> fixed scalar outputs

    def __post_init__(self) -> None:
        super().__post_init__()
        names: set[str] = set()
        for params in self.static_params_dict.values():
            for name in params:
                if name in names:
                    raise ValueError(
                        f"StaticParameterNode: duplicate param name {name!r} across categories — qualify it"
                    )
                names.add(name)


class NoiseParameterNode(IdempotentPrivilegedNode):
    """Per-episode noise bias/width, sampled at reset from the ADR ranges.
    RNG draw order: bias width, then bias per channel; object before robot;
    positions before widths.
    The range inputs are scalar tensors (0-d or ``(1,)``) that broadcast
    against the ``(n,)`` draws — no host sync at reset."""

    def __init__(
        self,
        cfg: NoiseParameterNodeCfg,
        env: DexProgramEnv,
        *,
        obj_pos_bias: Ref,
        obj_rot_bias: Ref,
        obj_pos_noise: Ref,
        obj_rot_noise: Ref,
        joint_pos_bias: Ref,
        joint_vel_bias: Ref,
        joint_pos_noise: Ref,
        joint_vel_noise: Ref,
    ) -> None:
        self.env = env
        self.obj_pos_bias = obj_pos_bias
        self.obj_rot_bias = obj_rot_bias
        self.obj_pos_noise = obj_pos_noise
        self.obj_rot_noise = obj_rot_noise
        self.joint_pos_bias = joint_pos_bias
        self.joint_vel_bias = joint_vel_bias
        self.joint_pos_noise = joint_pos_noise
        self.joint_vel_noise = joint_vel_noise
        N = self.info.num_envs
        for name in (
            "object_pos_noise_bias",
            "object_pos_noise_width",
            "object_rot_noise_bias",
            "object_rot_noise_width",
            "joint_pos_noise_bias",
            "joint_pos_noise_width",
            "joint_vel_noise_bias",
            "joint_vel_noise_width",
        ):
            setattr(self, name, OutTensor(shape=(N, 1)))

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        device = self.info.device
        if env_ids is None:
            env_ids = torch.arange(self.info.num_envs, device=device)
        n = env_ids.shape[0]

        obj_pos_bias_range = self.obj_pos_bias
        obj_rot_bias_range = self.obj_rot_bias
        obj_pos_noise_range = self.obj_pos_noise
        obj_rot_noise_range = self.obj_rot_noise
        robot_pos_bias_range = self.joint_pos_bias
        robot_vel_bias_range = self.joint_vel_bias
        robot_pos_noise_range = self.joint_pos_noise
        robot_vel_noise_range = self.joint_vel_noise

        # Draw object biases before object widths, then robot noise.
        w = obj_pos_bias_range * torch.rand(n, device=device)
        self.object_pos_noise_bias[env_ids, 0] = w * (torch.rand(n, device=device) - 0.5)
        w = obj_rot_bias_range * torch.rand(n, device=device)
        self.object_rot_noise_bias[env_ids, 0] = w * (torch.rand(n, device=device) - 0.5)
        self.object_pos_noise_width[env_ids, 0] = obj_pos_noise_range * torch.rand(n, device=device)
        self.object_rot_noise_width[env_ids, 0] = obj_rot_noise_range * torch.rand(n, device=device)

        # Robot noise
        w = robot_pos_bias_range * torch.rand(n, device=device)
        self.joint_pos_noise_bias[env_ids, 0] = w * (torch.rand(n, device=device) - 0.5)
        w = robot_vel_bias_range * torch.rand(n, device=device)
        self.joint_vel_noise_bias[env_ids, 0] = w * (torch.rand(n, device=device) - 0.5)
        self.joint_pos_noise_width[env_ids, 0] = robot_pos_noise_range * torch.rand(
            n, device=device
        )
        self.joint_vel_noise_width[env_ids, 0] = robot_vel_noise_range * torch.rand(
            n, device=device
        )


@dataclass(kw_only=True)
class NoiseParameterNodeCfg(NodeCfg):
    class_type = NoiseParameterNode


# ── wrench disturbance ───────────────────────────────────────────────────────


class WrenchNode(ProgressivePrivilegedNode):
    """Random force/torque on the object when a hand is near it. The task's
    apply-action hook calls step() once per physics substep, then writes the
    wrench to sim via obj.apply_wrench; the step performs no host sync.
    Non-idempotent: the direction re-rolls every ``trigger_every`` episode-steps."""

    def __init__(
        self,
        cfg: WrenchNodeCfg,
        env: DexProgramEnv,
        *,
        object_pos: Ref,
        per_arm_fk: list[Ref],
        object_mass: Ref,
        episode_step_count: Ref,
        max_linear_accel: Ref,
    ) -> None:
        self.env = env
        self.object_pos = object_pos
        self.per_arm_fk = per_arm_fk  # list of (N, num_pts·3)
        self.object_mass = object_mass  # (N, 1)
        self.episode_step_count = episode_step_count
        self.max_linear_accel = max_linear_accel
        N = self.info.num_envs
        self.wrench_force = OutTensor(shape=(N, 1, 3))
        self.wrench_torque = OutTensor(shape=(N, 1, 3))

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self.wrench_force[env_ids] = 0.0
        self.wrench_torque[env_ids] = 0.0

    def step(self) -> None:
        cfg = self.cfg
        N = self.info.num_envs
        device = self.info.device

        object_pos = self.object_pos
        apply_wrench = torch.zeros(N, dtype=torch.bool, device=device)
        for fk in self.per_arm_fk:
            pts = fk.view(N, -1, 3)
            dist = torch.norm(pts - object_pos[:, None, :], dim=-1).max(dim=-1).values
            apply_wrench = apply_wrench | (dist <= cfg.dist_threshold)

        object_mass = self.object_mass
        linear_accel = self.max_linear_accel * torch.rand(N, 1, device=device)
        max_force = (linear_accel * object_mass).unsqueeze(2)
        max_torque = (object_mass * linear_accel * cfg.torsional_radius).unsqueeze(2)

        forces = max_force * torch.nn.functional.normalize(
            torch.randn(N, 1, 3, device=device), dim=-1
        )
        torques = max_torque * torch.nn.functional.normalize(
            torch.randn(N, 1, 3, device=device), dim=-1
        )

        episode_step = self.episode_step_count
        trigger_mask = (episode_step.view(-1, 1, 1) % cfg.trigger_every) == 0

        wrench_force = torch.where(trigger_mask, forces, self.wrench_force)
        wrench_force = torch.where(
            apply_wrench[:, None, None], wrench_force, torch.zeros_like(wrench_force)
        )
        wrench_torque = torch.where(trigger_mask, torques, self.wrench_torque)
        wrench_torque = torch.where(
            apply_wrench[:, None, None], wrench_torque, torch.zeros_like(wrench_torque)
        )

        self.wrench_force = wrench_force
        self.wrench_torque = wrench_torque


@dataclass(kw_only=True)
class WrenchNodeCfg(NodeCfg):
    class_type = WrenchNode
    dist_threshold: float  # the task's hand-near-object radius
    trigger_every: int  # episode-steps between direction re-rolls
    torsional_radius: float = (
        0.01  # metres; force times this lever arm bounds the disturbance torque
    )
