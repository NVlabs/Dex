"""Curriculum: the ADR stepper and value provider, static and noise parameters,
episode state — the parameter state every other part reads.

Registers (in order): ``adr_stepper``, ``adr``, ``static``, ``noise_params``,
``episode``. Exposes ``mean_success``, the Feedback the success chain connects to the
stepper's success signal.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from dex_tensors.engine import Feedback

from dextrah.nodes.scene.adr_stepper import ADRStepperNodeCfg, adr_boundary

from .nodes.adr import ADRValueProviderNodeCfg
from .nodes.episode import EpisodeStateNodeCfg
from .nodes.params import NoiseParameterNodeCfg, StaticParameterNodeCfg

if TYPE_CHECKING:
    from collections.abc import Mapping

    from dex_tensors.engine import Tick

    from dextrah.envs.dex_program_env import DexProgramEnv
    from dextrah.nodes.scene.adr_stepper import ADRStepperSim


class Curriculum:
    """ADR level → interpolated parameters; static scalars; per-episode noise draws.

    Args:
        env: the Isaac Lab env (the stepper and the noise sampler are privileged).
        tick: the sim tick the episode mirror refreshes on.
        adr_custom_cfg_dict: the ADR table (``group -> param -> (start, end)``).
        num_adr_increments: the curriculum length the provider interpolates over.
        static_params_dict: the held scalars (``category -> name -> value``).
        log_linear_paths: ADR groups interpolated log-linearly (the fabric gains).
        adr_io: the stepper's ``sim_io``; None = the env's own ADR.
        sustained_success: a Feedback the task connects to a ``SuccessStreakNode``'s
            flag, on which the stepper then advances in place of the per-episode
            success gate; None = that gate.
    """

    def __init__(
        self,
        env: DexProgramEnv,
        *,
        tick: Tick,
        adr_custom_cfg_dict: Mapping[str, Mapping[str, tuple[float, float]]],
        num_adr_increments: int,
        static_params_dict: Mapping[str, Mapping[str, float]],
        log_linear_paths: tuple[str, ...],
        adr_io: ADRStepperSim | None = None,
        sustained_success: Feedback | None = None,
    ) -> None:
        self.mean_success = Feedback()
        self.adr_stepper = ADRStepperNodeCfg(**adr_boundary(env.cfg)).make(
            env,
            mean_success=self.mean_success,
            sustained_success=sustained_success,
            sim_io=adr_io,
        )
        self.adr = ADRValueProviderNodeCfg(
            adr_custom_cfg_dict=adr_custom_cfg_dict,
            num_adr_increments=num_adr_increments,
            log_linear_paths=log_linear_paths,
        ).make(adr_level=self.adr_stepper.adr_level)
        adr = self.adr
        self.static = StaticParameterNodeCfg(static_params_dict=static_params_dict).make()
        self.noise_params = NoiseParameterNodeCfg().make(
            env,
            obj_pos_bias=adr.object_state_noise_object_pos_bias,
            obj_rot_bias=adr.object_state_noise_object_rot_bias,
            obj_pos_noise=adr.object_state_noise_object_pos_noise,
            obj_rot_noise=adr.object_state_noise_object_rot_noise,
            joint_pos_bias=adr.robot_state_noise_robot_joint_pos_bias,
            joint_vel_bias=adr.robot_state_noise_robot_joint_vel_bias,
            joint_pos_noise=adr.robot_state_noise_robot_joint_pos_noise,
            joint_vel_noise=adr.robot_state_noise_robot_joint_vel_noise,
        )
        self.episode = EpisodeStateNodeCfg().make(env, refresh_on=tick.tick)
