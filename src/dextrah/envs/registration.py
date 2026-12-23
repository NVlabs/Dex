"""Program task registration: each ``gym_setup.py`` declares its tasks once, as ``TASKS``, and
registers them with ``register_program_tasks``.

Kit-free: listing the tasks imports every task's cfg module, so a host lists them before it
starts Kit (``dextrah.envs.list_tasks``).
"""

from __future__ import annotations

import enum
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, Literal

import gymnasium as gym

from dextrah.assets.trees import TASK_TREES_KWARG

if TYPE_CHECKING:
    from dextrah.assets.trees import TreeUse
    from dextrah.envs.program_env_cfg import ProgramEnvCfg

PROGRAM_ENV_ENTRY_POINT = "dextrah.envs.dex_program_env:DexProgramEnv"


class AgentKey(enum.Enum):
    """The gym kwarg dex-rl reads a task's agent yaml from (``dex_rl.utils.dex_rl_cfg``); a
    DAgger run reads the DAgger key first and falls back to the PPO one, and any other
    algorithm reads ``dex_rl_<algorithm>_entry_point_cfg``."""

    PPO = "dex_rl_entry_point_cfg"
    DAGGER = "dex_rl_dagger_entry_point_cfg"
    FOVEATED_PPO = "dex_rl_foveated_ppo_entry_point_cfg"


@dataclass(frozen=True)
class AgentYaml:
    """The agent yaml a task registers: ``yaml`` in the package ``package``, under ``key``."""

    key: AgentKey
    package: str
    yaml: str

    @property
    def entry(self) -> str:
        return f"{self.package}:{self.yaml}"


class NoAgentYaml(enum.Enum):
    """A task that registers no agent yaml: each run names its own (``--config_path``), and
    the dex-rl host refuses a run that does not."""

    SUPPLIED_BY_RUN = "supplied by run"


SUPPLIED_BY_RUN: Final = NoAgentYaml.SUPPLIED_BY_RUN


@dataclass(frozen=True)
class TaskEntry:
    """One registered program task: its gym id, its env cfg class, its agent yaml and the store
    trees it reads (``dextrah.assets.trees``; most tasks read none)."""

    id: str
    cfg_cls: type[ProgramEnvCfg]
    agent: AgentYaml | Literal[NoAgentYaml.SUPPLIED_BY_RUN]
    # Out of the generated hash, which a dict would make raise; equality still compares it.
    asset_trees: Mapping[str, TreeUse] = field(default_factory=dict, hash=False)


def register_program_tasks(tasks: tuple[TaskEntry, ...]) -> None:
    """Register ``tasks`` with gym, each building ``DexProgramEnv`` from its cfg class.

    Raises:
        ValueError: An id appears twice in ``tasks``.
        TypeError: A task's agent is neither an ``AgentYaml`` nor ``SUPPLIED_BY_RUN``.
    """
    duplicates = sorted(
        task_id for task_id, count in Counter(task.id for task in tasks).items() if count > 1
    )
    if duplicates:
        raise ValueError(f"program task id(s) declared twice in one TASKS: {duplicates}")
    # Every entry's agent is checked before any registers, so a malformed agent registers nothing.
    task_kwargs: list[tuple[str, dict[str, object]]] = []
    for task in tasks:
        kwargs: dict[str, object] = {"env_cfg_entry_point": task.cfg_cls}
        if isinstance(task.agent, AgentYaml):
            kwargs[task.agent.key.value] = task.agent.entry
        elif task.agent is SUPPLIED_BY_RUN:
            pass
        else:
            raise TypeError(
                f"program task {task.id}: agent must be an AgentYaml or SUPPLIED_BY_RUN, "
                f"got {task.agent!r}"
            )
        if task.asset_trees:
            kwargs[TASK_TREES_KWARG] = dict(task.asset_trees)
        task_kwargs.append((task.id, kwargs))
    for task_id, kwargs in task_kwargs:
        gym.register(
            id=task_id,
            entry_point=PROGRAM_ENV_ENTRY_POINT,
            disable_env_checker=True,
            kwargs=kwargs,
        )
