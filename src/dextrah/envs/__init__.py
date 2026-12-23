"""Dextrah environments and task registration."""

import importlib
from typing import Any

# The modules that register program tasks: each declares its ids once, in its ``TASKS``.
PROGRAM_TASK_MODULES = (
    "dextrah.envs.droid.lift.gym_setup",
    "dextrah.envs.kuka_allegro.cspace_reposing.gym_setup",
    "dextrah.envs.kuka_allegro.insertion.fmb.gym_setup",
    "dextrah.envs.kuka_allegro.lift.gym_setup",
    "dextrah.envs.rizon_sharpa.clutter_lift.gym_setup",
    "dextrah.envs.rizon_sharpa.cspace_reposing.gym_setup",
    "dextrah.envs.rizon_sharpa.insertion.bookshelf_shoe.gym_setup",
    "dextrah.envs.rizon_sharpa.insertion.fmb.gym_setup",
    "dextrah.envs.rizon_sharpa.insertion.lw_test_tube.gym_setup",
    "dextrah.envs.rizon_sharpa.insertion.motor_rotor.gym_setup",
    "dextrah.envs.rizon_sharpa.insertion.plug_socket.gym_setup",
    "dextrah.envs.rizon_sharpa.lift.gym_setup",
)


def _task_modules() -> dict[str, str]:
    """Each registered task id and the module declaring it, importing (and so registering)
    every module of ``PROGRAM_TASK_MODULES``.

    Raises:
        ValueError: Two modules declare one id.
    """
    owners: dict[str, str] = {}
    for module_path in PROGRAM_TASK_MODULES:
        for task in importlib.import_module(module_path).TASKS:
            if task.id in owners:
                raise ValueError(
                    f"task id {task.id} is declared by both {owners[task.id]} and {module_path}"
                )
            owners[task.id] = module_path
    return owners


def register_task(task_name: str) -> None:
    """Register a task with gym by importing the program task modules.

    Every module of ``PROGRAM_TASK_MODULES`` is imported, not only the one declaring
    ``task_name``: an id is unique only across the whole set, so a duplicate fails here
    as it does in ``list_tasks``. Python's module cache makes a repeat call a lookup.

    Args:
        task_name: Name of the task (e.g., "Dextrah-KukaAllegro-Cspace-Lift-Program")

    Raises:
        ValueError: No module declares ``task_name``.
    """
    owners = _task_modules()
    if task_name not in owners:
        raise ValueError(f"Unknown task: {task_name}. Available tasks: {sorted(owners)}")


def list_tasks() -> list[str]:
    """Every registered task id, sorted."""
    return sorted(_task_modules())


def finalize_env_cfg(env_cfg: Any) -> None:
    """Pre-``gym.make`` env-cfg check shared by the training and play hosts.

    A dextrah task registers a ``ProgramEnvCfg``: the program carries its own
    obs layout and the env builds it at construction, so there is nothing to
    finalize.

    Args:
        env_cfg: the instantiated env cfg from the gym registry.

    Raises:
        TypeError: the cfg is not a ``ProgramEnvCfg``.
    """
    # Imported here, not at module scope: the protocol module loads Isaac
    # Lab's cfg surface, and the dex-rl host imports this package before it
    # starts Kit in-process (see dextrah.training.teacher_adr).
    from dextrah.envs.program_env_cfg import ProgramEnvCfg

    if not isinstance(env_cfg, ProgramEnvCfg):
        raise TypeError(f"unknown env cfg type {type(env_cfg).__name__}: expected a ProgramEnvCfg")
