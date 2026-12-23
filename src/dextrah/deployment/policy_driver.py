"""Capture-ready dex-rl policy inference for the robot loop.

``DexRLPolicyDriver`` adapts dex-rl's ``PolicyPlayer`` to a form CUDA graph
capture can record:

- **Checked inputs**: the post-graph observations must match the restored
  policy's ``obs_specs`` by name, shape and dtype before the first inference.
- **Fixed outputs**: ``forward()`` copies each prediction into the same action
  (and object-position) buffers every tick; callers ``copy_`` from them.
- **Stable state**: recurrent state keeps its storage across inference, and a
  reset after capture preserves the addresses the captured graph reads.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Protocol, cast

import torch

if TYPE_CHECKING:
    from dex_rl.models.policies.composed import ComposedPolicy
    from dex_rl.utils.policy_player import PolicyOutput


class DeploymentPolicyDriver(Protocol):
    """Inference surface consumed by the single-process robot loop.

    The host owns the phase: zero requests a new decision and subsequent phases
    select its cached actions. The default zero preserves single-action callers
    and explicit decision/warmup calls; it does not advance the phase implicitly.
    """

    @property
    def action_chunk_size(self) -> int: ...

    @property
    def has_pred_obj(self) -> bool: ...

    @property
    def pred_obj(self) -> torch.Tensor: ...

    def forward(
        self,
        policy_obs: dict[str, torch.Tensor],
        chunk_step: int = 0,
    ) -> torch.Tensor: ...

    def validate_capture_state_storage(
        self,
        policy_obs: dict[str, torch.Tensor],
    ) -> None: ...

    def capture(self, policy_obs: dict[str, torch.Tensor]) -> None: ...

    def replay(self, chunk_step: int = 0) -> torch.Tensor: ...

    def reset(self, env_ids: torch.Tensor | None = None) -> None: ...


class _TensorSpec(Protocol):
    @property
    def shape(self) -> tuple[int, ...]: ...

    @property
    def dtype(self) -> str: ...


def _validate_dex_rl_policy_observations(
    policy_obs: Mapping[str, torch.Tensor],
    obs_specs: Mapping[str, _TensorSpec],
) -> None:
    """Match post-graph observations to the restored policy's input schema."""
    actual_keys = set(policy_obs)
    expected_keys = set(obs_specs)
    if actual_keys != expected_keys:
        raise ValueError(
            "dex-rl deployment observation keys do not match the checkpoint: "
            f"missing {sorted(expected_keys - actual_keys)}, "
            f"unexpected {sorted(actual_keys - expected_keys)}."
        )
    for name, spec in obs_specs.items():
        tensor = policy_obs[name]
        actual_shape = tuple(tensor.shape[1:])
        expected_shape = tuple(spec.shape)
        if actual_shape != expected_shape:
            raise ValueError(
                f"dex-rl deployment observation {name!r} shape {actual_shape} "
                f"does not match checkpoint obs_specs shape {expected_shape}."
            )
        actual_dtype = str(tensor.dtype).removeprefix("torch.")
        if actual_dtype != spec.dtype:
            raise ValueError(
                f"dex-rl deployment observation {name!r} dtype "
                f"{actual_dtype!r} does not match checkpoint obs_specs dtype "
                f"{spec.dtype!r}."
            )


class DexRLPolicyDriver:
    """Capture-ready adapter around dex-rl's algorithm-neutral player."""

    def __init__(
        self,
        policy_obs_template: dict[str, torch.Tensor],
        action_dim: int,
        policy_cfg: dict,
        checkpoint_path: str,
        device: str,
        *,
        env_stated: Mapping[str, int],
    ) -> None:
        from dex_rl.core.rollout_policy import check_env_stated
        from dex_rl.utils.policy_player import PolicyPlayer

        self._player = PolicyPlayer(
            checkpoint_path,
            policy_cfg,
            device=device,
            num_envs=1,
        )
        policy = cast("ComposedPolicy", self._player.policy)
        policy.eval()
        expected = policy.env_stated_values()
        unused = env_stated.keys() - expected.keys()
        if unused:
            raise ValueError(f"commanded statements {sorted(unused)} have no policy identity")
        check_env_stated(
            expected,
            {
                "aux_info": {
                    key: torch.tensor([[value]], dtype=torch.int64)
                    for key, value in env_stated.items()
                }
            },
        )
        self._packing = None
        if policy_cfg.get("pack_policy_obs", False):
            from dex_rl.utils.obs_config import ObsConfig

            self._packing = ObsConfig(
                policy_keys=policy_cfg["obs_groups"]["obs"], pack_policy_obs=True
            )
        policy_obs_template = self._inputs(policy_obs_template)
        _validate_dex_rl_policy_observations(
            policy_obs_template,
            policy.obs_specs,
        )
        self._action_chunk_size = self._player.runtime.action_chunk_size
        self._action = torch.zeros(1, action_dim, device=device)
        self._pred_obj = torch.zeros(1, 3, device=device)
        if self._action_chunk_size == 1:
            # Views let output copies write directly into the fixed public buffers,
            # preserving single-action storage addresses without a second copy.
            self._action_chunk = self._action.unsqueeze(1)
            self._pred_obj_chunk = self._pred_obj.unsqueeze(1)
        else:
            self._action_chunk = torch.zeros(1, self._action_chunk_size, action_dim, device=device)
            self._pred_obj_chunk = torch.zeros(1, self._action_chunk_size, 3, device=device)
        self._cuda_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._state_addresses_captured = False

        initial = self._player.predict(policy_obs_template)
        self._has_pred_obj = "pred_object_pos" in initial.outputs
        self._copy_output(initial)
        if self._has_pred_obj and self._action_chunk_size > 1:
            self._pred_obj.copy_(self._pred_obj_chunk[:, 0])
        self._player.reset()

    def _inputs(self, obs):
        from dex_rl.algos.sapg.models import SapgPlaybackPolicy

        if self._packing is not None:
            obs, _ = self._packing.extract(obs)
        if isinstance(self._player.policy, SapgPlaybackPolicy):
            obs = self._player.policy.inference_inputs(obs)
        return obs

    @property
    def action_chunk_size(self) -> int:
        """Number of control actions emitted by each policy inference."""
        return self._action_chunk_size

    @property
    def has_pred_obj(self) -> bool:
        """Whether the policy exposes a named object-position prediction."""
        return self._has_pred_obj

    @property
    def pred_obj(self) -> torch.Tensor:
        """Fixed-address next-state forecast for the current chunk control."""
        if not self.has_pred_obj:
            raise RuntimeError("Policy has no object-position prediction head.")
        return self._pred_obj

    def _copy_output(self, output: PolicyOutput) -> None:
        action = output.action.unsqueeze(1) if self._action_chunk_size == 1 else output.action
        if action.shape != self._action_chunk.shape:
            expected_shape = (
                self._action.shape if self._action_chunk_size == 1 else self._action_chunk.shape
            )
            raise ValueError(
                f"dex-rl policy action shape {tuple(output.action.shape)} is incompatible "
                f"with action_chunk_size={self._action_chunk_size}; expected "
                f"{tuple(expected_shape)} "
                "(batch, action_dim) for a single action or "
                "(batch, chunk_size, action_dim) for multiple actions."
            )
        self._action_chunk.copy_(action)
        if "pred_object_pos" in output.outputs:
            prediction = output.outputs["pred_object_pos"]
            if self._action_chunk_size == 1:
                prediction = prediction.unsqueeze(1)
            if prediction.shape != self._pred_obj_chunk.shape:
                raise ValueError(
                    f"dex-rl pred_object_pos shape {tuple(prediction.shape)} does "
                    f"not match deployment shape {tuple(self._pred_obj_chunk.shape)}"
                )
            self._pred_obj_chunk.copy_(prediction)

    def forward(
        self,
        policy_obs: dict[str, torch.Tensor],
        chunk_step: int = 0,
    ) -> torch.Tensor:
        """Infer at a chunk boundary and select one fixed-buffer action."""
        self._validate_chunk_step(chunk_step)
        if chunk_step == 0:
            self._copy_output(self._player.predict(self._inputs(policy_obs)))
        if self._action_chunk_size > 1:
            self._action.copy_(self._action_chunk[:, chunk_step])
        if self._has_pred_obj and self._action_chunk_size > 1:
            self._pred_obj.copy_(self._pred_obj_chunk[:, chunk_step])
        if self._action.is_cuda and torch.cuda.is_current_stream_capturing():
            self._state_addresses_captured = True
        return self._action

    def capture(self, policy_obs: dict[str, torch.Tensor]) -> None:
        """Warm up and capture inference/selection for every chunk step."""
        if self._cuda_graphs:
            raise RuntimeError("DexRLPolicyDriver.capture: already captured.")
        self.validate_capture_state_storage(policy_obs)
        warmup_stream = torch.cuda.Stream()
        warmup_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup_stream):
            for _ in range(3):
                for chunk_step in range(self.action_chunk_size):
                    self.forward(policy_obs, chunk_step)
        torch.cuda.current_stream().wait_stream(warmup_stream)

        first_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(first_graph):
            self.forward(policy_obs, 0)
        self._cuda_graphs[0] = first_graph
        # Phase graphs share fixed output buffers and replay serially in phase
        # order. They must never run concurrently in this shared allocation pool.
        for chunk_step in range(1, self.action_chunk_size):
            cuda_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cuda_graph, pool=first_graph.pool()):
                self.forward(policy_obs, chunk_step)
            self._cuda_graphs[chunk_step] = cuda_graph

    def validate_capture_state_storage(
        self,
        policy_obs: dict[str, torch.Tensor],
    ) -> None:
        """Require dex-rl recurrent state to be safe for graph capture."""
        self._player.validate_capture_state_storage(self._inputs(policy_obs))

    def replay(self, chunk_step: int = 0) -> torch.Tensor:
        """Replay the captured inference or selection for one chunk step."""
        self._validate_chunk_step(chunk_step)
        if not self._cuda_graphs:
            raise RuntimeError("DexRLPolicyDriver.replay: policy is not captured.")
        self._cuda_graphs[chunk_step].replay()
        return self._action

    def _validate_chunk_step(self, chunk_step: int) -> None:
        if not 0 <= chunk_step < self.action_chunk_size:
            raise ValueError(
                f"chunk_step must be in [0, {self.action_chunk_size}), got {chunk_step}."
            )

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Reset recurrent policy state without invalidating captured storage."""
        if env_ids is None:
            dones = None
        else:
            dones = torch.zeros(1, dtype=torch.bool, device=self._action.device)
            dones[env_ids] = True
        self._player.reset(
            dones,
            preserve_state_addresses=self._state_addresses_captured,
        )
        self._action_chunk.zero_()
        self._action.zero_()
