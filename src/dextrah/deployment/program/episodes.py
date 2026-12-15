"""Per-episode success accounting for the program sim plant.

The SHM plant (``sim_worker``) counts episodes by the task's success truncation (time in the
success region reached the run's ``success_timeout``) latched over the episode, an episode counted
at its done step. The signal is the one the plan declares as the sim process's ``success`` output,
never a key the plant names. The plant reads it raw (``Graph.buffer``) right after ``env.step``:
that is the value the step's ``_get_dones`` computed before the done envs reset, where a resolving
read would re-run it from the reset dwell.

Only episodes that begin after ``start`` count: before the robot's first command the plant free-runs on
a held target, and the episode in progress when it lands is partly the hold's, so neither is a policy
episode as training counts them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from dextrah.deployment.program.schema import REEXPORT
from dextrah.program.contract import PORT, PROCESS


def success_key(plan: dict[str, Any], source: str) -> str:
    """The ref key of the plan's declared success surface: the sim process's ``success`` output.

    Args:
        plan: a validated deployment plan.
        source: where the plan came from (its path), for the message.

    Raises:
        ValueError: the plan's sim process declares no ``success`` output.
    """
    outputs = plan["processes"][PROCESS.SIM]["outputs"]
    if PORT.SUCCESS not in outputs:
        raise ValueError(
            f"the plan {source} declares no {PORT.SUCCESS!r} output on its {PROCESS.SIM!r} process "
            f"(outputs: {sorted(outputs)}): the sim plant counts episode successes from the task's "
            f"declared success surface — {REEXPORT}"
        )
    return outputs[PORT.SUCCESS]


@dataclass(frozen=True)
class EpisodeRecord:
    """One counted episode: its 1-based index among counted episodes, its env, the physics steps it
    ran, whether it succeeded, and the successes counted up to and including it."""

    index: int
    env: int
    steps: int
    success: bool
    successes: int

    def line(self) -> str:
        """The per-episode log line the plant prints."""
        return (
            f"episode={self.index} env={self.env} steps={self.steps} "
            f"success={int(self.success)} rate={self.successes}/{self.index}"
        )


class EpisodeSuccessCounter:
    """Latch each env's success over its episode and count the episode at its done step.

    Args:
        num_envs: the plant env's env count.
        device: the device of the success and done tensors.
        physics_steps_per_update: the physics steps one env step runs (the plant env's decimation),
            so the plant reports episode lengths in physics steps.
    """

    def __init__(
        self, num_envs: int, device: torch.device | str, *, physics_steps_per_update: int
    ) -> None:
        if physics_steps_per_update < 1:
            raise ValueError(
                f"physics_steps_per_update must be positive, got {physics_steps_per_update}"
            )
        self._physics_steps_per_update = physics_steps_per_update
        self.episodes = 0
        self.successes = 0
        self._latch = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self._steps = torch.zeros(num_envs, dtype=torch.long, device=device)
        # whether each env's current episode began after start()
        self._counted = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self._started = False

    def start(self) -> None:
        """Count every env's episodes from its next one on: the one in progress began before."""
        self._started = True

    def update(self, success: torch.Tensor, done: torch.Tensor) -> list[EpisodeRecord]:
        """Fold one env step in: the step's success truncation and done flags, each ``(num_envs,)``
        bool as the step computed them (the done step's values, read before any reset read).

        Reading the done flags syncs the host once per step; the plant copies its outputs to the host
        every step already.

        Returns:
            The episodes this step counted, in env order.
        """
        self._latch |= success
        self._steps += self._physics_steps_per_update
        if not bool(done.any()):
            return []
        ended = done.nonzero().flatten()
        counted = self._counted[ended].tolist()
        latched = self._latch[ended].tolist()
        steps = self._steps[ended].tolist()
        records = []
        for env, count, hit, length in zip(ended.tolist(), counted, latched, steps, strict=True):
            if not count:
                continue
            self.episodes += 1
            self.successes += int(hit)
            records.append(EpisodeRecord(self.episodes, env, length, hit, self.successes))
        self._latch[ended] = False
        self._steps[ended] = 0
        self._counted[ended] = self._started
        return records
