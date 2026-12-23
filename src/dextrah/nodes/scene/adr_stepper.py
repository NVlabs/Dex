"""The ADR stepper: owns the ADR level, advanced in reset() from the success metric."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import torch
import torch.distributed as dist
from dex_tensors.engine import NodeCfg, OutTensor, Ref

from dextrah.adr.events import refresh_adr_events
from dextrah.physics.backend import PhysicsBackend
from dextrah.program.bases import IdempotentPrivilegedNode

from .sim_io import resolve_sim_io

if TYPE_CHECKING:
    from dextrah.envs.dex_program_env import DexProgramEnv


# ── ADR stepper + gravity (held) ────────────────────────────────────────────


class ADRStepperSim(Protocol):
    """The simulator side of ``ADRStepperNode``: ``setup`` (idempotent) runs
    first at every entry that reads the curriculum — ``reset``,
    ``num_increments``, ``global_min_increment``, ``set_num_increments``."""

    def setup(self, node: ADRStepperNode) -> None:
        """Bind the env's ADR, event manager and starting increment (idempotent)."""


class IsaacADRStepper:
    """``ADRStepperSim``'s default: the node's own setup from the env."""

    def setup(self, node: ADRStepperNode) -> None:
        node._ensure_setup()


# Backend-neutral: the curriculum writes event-term ranges on either simulator.
ADR_STEPPER_SIMS = {PhysicsBackend.PHYSX: IsaacADRStepper, PhysicsBackend.NEWTON: IsaacADRStepper}


class ADRStepperNode(IdempotentPrivilegedNode):
    """Owns adr_level. HELD: the level advances inside reset() on the
    episode boundary, gated by the success metric and the multi-GPU minimum
    — externally progressed state, never stepped in the cycle. Its setup
    goes through ``sim_io`` (an ``ADRStepperSim``; None = ``IsaacADRStepper``)."""

    def __init__(
        self,
        cfg: ADRStepperNodeCfg,
        env: DexProgramEnv,
        *,
        mean_success: Ref | None = None,
        follow_fraction: Ref | None = None,
        sustained_success: Ref | None = None,
        sim_io: ADRStepperSim | None = None,
    ) -> None:
        self._sim_io = resolve_sim_io(
            type(self).__name__, sim_io, ADRStepperSim, ADR_STEPPER_SIMS, env
        )
        self.env = env
        # Feedback onto SuccessMetricNode's OWNED state: the end-of-episode
        # success rate, held across the reset pass. None at deploy.
        self.mean_success = mean_success
        # FOLLOW MODE (multi-peg run): with follow_fraction
        # wired (a curriculum track's fraction, held state, one reset
        # pass behind), the ADR level is DERIVED from it instead of
        # earned on the success gate: level = num_adr_increments x
        # min(1, fraction / cfg.follow_span). The physics ranges then
        # widen with the task ladder (full at fraction == follow_span)
        # and the stepper's own gate/dwell are not consulted.
        self.follow_fraction = follow_fraction
        # STREAK MODE: with sustained_success wired (a SuccessStreakNode's
        # flag, held state), the level advances by one at the reset of every
        # env that the flag forces, in place of the per-episode success gate
        # and its patience. A curriculum paced this way moves as soon as the
        # population holds success, not once per patience of episodes.
        self.sustained_success = sustained_success
        if follow_fraction is not None and sustained_success is not None:
            raise ValueError(
                "ADRStepperNode: follow_fraction derives the level and "
                "sustained_success advances it; wire one"
            )
        self.adr_level = OutTensor(shape=())
        self._setup_done = False

    def _ensure_setup(self) -> None:
        if self._setup_done:
            return
        from dextrah.adr.curriculum import DextrahADR

        env = self.env
        cfg = self.cfg
        self._event_manager = env.event_manager
        # int32: IL3's warp-backed event pipeline rejects int64 env ids
        self._all_env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int32)
        self._adr = DextrahADR(env.event_manager, cfg.adr_cfg_dict, cfg.adr_custom_cfg_dict)
        # starting_adr_increments is fully derived by the env cfg
        # (resolve_adr_start, reached through assemble_runtime_cfg at build,
        # pins it to max for start_at_max_adr) — the node
        # only consumes it.
        self._adr.set_num_increments(cfg.starting_adr_increments)
        self._step_since_last_change = 0
        self.local_increment = torch.tensor(
            cfg.starting_adr_increments, device=env.device, dtype=torch.int64
        )
        self._global_min_increment = self.local_increment.clone()
        self._setup_done = True

    def sync_multi_gpu(self) -> None:
        """all_reduce MIN across ranks — called by the driver every cycle
        from a callsite that runs on ALL ranks (Program.sync_multi_gpu)."""
        if not self._setup_done:
            return
        local = self.local_increment.clone()
        if int(os.environ.get("WORLD_SIZE", 1)) > 1:
            dist.all_reduce(local, op=dist.ReduceOp.MIN)
        self._global_min_increment = local

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self._sim_io.setup(self)
        # Both flags gate follow mode as they gate the success-rate stepper: with enable_adr
        # off, or advancement off (a student pinned to its teacher's level, a DR-off comparison
        # run), the level stays at starting_adr_increments whatever the track does.
        if self.cfg.enable_adr and self.cfg.enable_adr_advancement:
            if self.follow_fraction is not None:
                self._follow_track()
            else:
                self._check_and_advance_adr(env_ids)
        self.adr_level = torch.tensor(float(self._adr.num_increments()), device=self.env.device)

    def _follow_track(self) -> None:
        span = float(self.cfg.follow_span)
        if not span > 0.0:
            raise ValueError("ADRStepperNodeCfg.follow_span must be > 0")
        fraction = float(self.follow_fraction.item())
        target = int(round(self.cfg.num_adr_increments * min(1.0, max(0.0, fraction / span))))
        if target == int(self._adr.num_increments()):
            return
        # set_num_increments re-derives every event-manager term range
        # from the boot baseline, so the level may move either way; the
        # refresh pushes the new ranges into every env's live scene, past
        # the episode-reset dwell Newton declares on the terms
        self._adr.set_num_increments(target)
        if self._event_manager is not None:
            refresh_adr_events(self.env, self._event_manager, self._all_env_ids)
        self.local_increment.fill_(target)
        self._global_min_increment = self.local_increment.clone()

    def _check_and_advance_adr(self, env_ids: torch.Tensor | None) -> None:
        cfg = self.cfg
        if self.sustained_success is not None:
            # Owned progressive state like mean_success below: the flag of
            # the step that ended the episodes. Every rank counted the same
            # pooled success, so all ranks are ready on the same reset.
            ready = bool(self.sustained_success.item())
            if ready and env_ids is not None and len(env_ids) != self.env.num_envs:
                raise RuntimeError(
                    "ADRStepperNode: sustained success ends every env's "
                    f"episode at once, but this reset covers {len(env_ids)} "
                    f"of {self.env.num_envs} envs"
                )
        else:
            if self.mean_success is not None:
                # Owned progressive state stepped at the last _get_dones - the
                # end-of-episode value by construction. Re-resolving the
                # stateless chain here instead would see the RESPAWNED object,
                # since sources reset before the stepper in registration order.
                success_flag = bool(self.mean_success.item() > cfg.success_for_adr)
            else:
                success_flag = False
            ready = bool(
                self._step_since_last_change >= cfg.min_steps_for_dr_change
                and success_flag
                and self.local_increment == self._global_min_increment
            )
        if ready:
            self._step_since_last_change = 0
            self._adr.increase_ranges(increase_counter=True)
            if self._event_manager is not None:
                refresh_adr_events(self.env, self._event_manager, self._all_env_ids)
            self.local_increment = torch.tensor(
                self._adr.num_increments(), device=self.env.device, dtype=torch.int64
            )
        else:
            self._step_since_last_change += 1

    def num_increments(self) -> int:
        self._sim_io.setup(self)
        return self._adr.num_increments()

    def global_min_increment(self) -> int:
        """The last synchronized cross-rank minimum, for checkpointing.

        A cached read — no collective runs, so a checkpoint save need not
        run on every rank. Equals the local count until a ``sync_multi_gpu``
        after the ranks diverge.
        """
        self._sim_io.setup(self)
        return int(self._global_min_increment.item())

    def set_num_increments(self, increment: int) -> None:
        """Restore ADR ranges and synchronization state without advancing."""
        self._sim_io.setup(self)
        self._adr.set_num_increments(increment)
        increment = self._adr.num_increments()
        self.local_increment.fill_(increment)
        self._global_min_increment.fill_(increment)
        self._step_since_last_change = 0
        # OutTensor(shape=()) allocates this held buffer at graph build.
        self.adr_level.fill_(float(increment))

    # ── swap-continuity carry ────────────────────────────────────────────
    # The ladder is per-node-instance state, so a graph rebuild would
    # restart it at starting_adr_increments. Worse, a fresh DextrahADR
    # snapshots its "pristine" baseline from the CURRENT (already-advanced)
    # event-manager term params, so even an explicit rewind interpolates
    # against the wrong origin. The blob therefore carries both the ladder
    # position AND the true boot-time baseline.

    def get_state(self) -> dict[str, Any] | None:
        if not self._setup_done:
            return None  # never ran: nothing to carry
        import copy

        return {
            "adr_increment": int(self._adr.num_increments()),
            "step_since_last_change": int(self._step_since_last_change),
            "baseline": copy.deepcopy(self._adr.adr_cfg_dict_initial),
        }

    def set_state(self, blob: dict[str, Any]) -> None:
        import copy

        baseline = copy.deepcopy(blob["baseline"])
        increment = int(blob["adr_increment"])
        steps_since_change = int(blob["step_since_last_change"])
        self._ensure_setup()
        self._adr.adr_cfg_dict_initial = baseline
        # Re-derives every event-manager term range from the (restored)
        # pristine baseline — the live randomization follows the ladder.
        self._adr.set_num_increments(increment)
        self._step_since_last_change = steps_since_change
        self.local_increment.fill_(increment)
        self._global_min_increment = self.local_increment.clone()
        self.adr_level = torch.tensor(float(increment), device=self.env.device)


@dataclass(kw_only=True)
class ADRStepperNodeCfg(NodeCfg):
    class_type = ADRStepperNode
    # follow mode: the track fraction at which the ADR level reaches
    # num_adr_increments (1.0 = the whole ladder; the stand -> insert
    # ladder uses its phase split so the physics is fully randomized
    # before the hole work begins)
    follow_span: float = 1.0
    # The env cfg's curriculum (adr_boundary): the event dict assemble_runtime_cfg
    # built and the custom table, both by reference; the settled start; the two
    # switches; the length; the success gate and its patience in env steps.
    adr_cfg_dict: dict[str, Any]
    # Custom parameter endpoints interpolated alongside the physics event ranges.
    adr_custom_cfg_dict: dict[str, Any]
    # Initial ADR level before any carried curriculum state is restored.
    starting_adr_increments: int
    # Enable ADR event and custom-parameter updates.
    enable_adr: bool
    # Allow success-gated level changes instead of holding the starting level.
    enable_adr_advancement: bool
    # Level at which every ADR range reaches its full endpoint.
    num_adr_increments: int
    # Success-rate threshold used to advance the ADR level.
    success_for_adr: float
    # Environment control steps required between ADR level changes.
    min_steps_for_dr_change: int


def adr_boundary(env_cfg: Any) -> dict[str, Any]:
    """The ``ADRStepperNodeCfg`` fields a task builder resolves from the env cfg.
    The build runs after ``assemble_runtime_cfg`` and every host's ADR writes
    (teacher pin, sim restore, deploy override), so these are the values the
    stepper's setup read."""
    return {
        "adr_cfg_dict": env_cfg.adr_cfg_dict,
        "adr_custom_cfg_dict": env_cfg.adr_custom_cfg_dict,
        "starting_adr_increments": env_cfg.starting_adr_increments,
        "enable_adr": env_cfg.enable_adr,
        "enable_adr_advancement": env_cfg.enable_adr_advancement,
        "num_adr_increments": env_cfg.num_adr_increments,
        "success_for_adr": env_cfg.success_for_adr,
        "min_steps_for_dr_change": env_cfg.min_steps_for_dr_change,
    }
