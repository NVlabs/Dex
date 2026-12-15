"""Student ADR from the teacher checkpoint's sidecar.

A distillation student runs at the curriculum position its teacher was
trained to, and stays there. The teacher's actions are only meaningful on
the distribution it saw: a student annealing its own curriculum, or
starting at the curriculum max under a teacher that never got there,
imitates out of distribution. The position comes from the teacher
checkpoint's CheckpointMetadata sidecar — the same per-checkpoint record
deploy seeds ``adr_level`` from.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

from dextrah.deployment.checkpoint_metadata import sidecar_adr_increments, sidecar_path

if TYPE_CHECKING:
    from dextrah.envs.program_env_cfg import ProgramEnvCfg

ADR_START_OVERRIDE = "env.starting_adr_increments"
ADR_ADVANCEMENT_OVERRIDE = "env.enable_adr_advancement"
# The flag under which the env build lifts the curriculum start to max (resolve_adr_start).
MAX_START_OVERRIDE = "env.start_at_max_adr"


class AdrEnvCfg(Protocol):
    """The ADR fields an external task's env cfg carries for the teacher pin."""

    start_at_max_adr: bool
    num_adr_increments: int
    starting_adr_increments: int
    enable_adr_advancement: bool


def teacher_adr_increments(teacher_ckpt_path: str) -> int:
    """The ADR increment count the teacher checkpoint was saved at.

    Raises:
        FileNotFoundError, ValueError: see ``sidecar_adr_increments``.
    """
    return sidecar_adr_increments(
        sidecar_path(teacher_ckpt_path),
        "a distillation student takes its ADR level from the teacher checkpoint's sidecar",
    )


def _check_max_start_flag(env_cfg: AdrEnvCfg | ProgramEnvCfg) -> None:
    """Refuse a student run that moves ``start_at_max_adr`` off the value its task states.

    Set by the run, the flag would lift the student's start to max over its pin.
    """
    # Deferred, as in pin_env_adr_to_teacher.
    from dextrah.envs.program_env_cfg import ProgramEnvCfg

    if isinstance(env_cfg, ProgramEnvCfg):
        stated = type(env_cfg)().start_at_max_adr
    else:
        stated = False
    if env_cfg.start_at_max_adr != stated:
        raise ValueError(
            f"start_at_max_adr={env_cfg.start_at_max_adr} on a distillation student whose task "
            f"states {stated}: a student starts at its teacher checkpoint's ADR level or at the "
            "start its run states — remove start_at_max_adr from the recipe / agent cfg"
        )


def pin_env_adr_to_teacher(env_cfg: AdrEnvCfg | ProgramEnvCfg, teacher_ckpt_path: str) -> int:
    """Start the student env at the teacher's ADR level and freeze it there.

    Sets ``starting_adr_increments`` and clears ``enable_adr_advancement`` on
    ``env_cfg``; must run before the env is built, since the ADR nodes read
    both at setup. A program cfg pins through ``resolve_adr_start``, the
    protocol's one home of the pin; an external task's cfg is pinned here.

    Returns:
        The pinned increment count.

    Raises:
        ValueError: ``start_at_max_adr`` differs from the value the task states
            (an external task states none) — the ADR nodes would pin the
            curriculum at max over this — or the teacher's level is outside
            this env's curriculum.
    """
    # Imported here, not at module scope: the training hosts import this
    # module in their early launcher block, ahead of the task/config imports,
    # and the dex-rl host starts Kit in-process after that block for
    # --task_module runs. The protocol module loads Isaac Lab's cfg surface
    # with pip OpenUSD — a second native USD library once Isaac Sim starts in
    # the same process (simulation_runtime.py).
    from dextrah.envs.program_env_cfg import ProgramEnvCfg, resolve_adr_start

    _check_max_start_flag(env_cfg)
    teacher_level = teacher_adr_increments(teacher_ckpt_path)
    if isinstance(env_cfg, ProgramEnvCfg):
        start = resolve_adr_start(env_cfg, teacher_level)
    else:
        if not 0 <= teacher_level <= env_cfg.num_adr_increments:
            raise ValueError(
                f"teacher ADR increments {teacher_level} lie outside this env's curriculum "
                f"0..{env_cfg.num_adr_increments}"
            )
        env_cfg.starting_adr_increments = teacher_level
        env_cfg.enable_adr_advancement = False
        start = teacher_level
    if start == teacher_level:
        print(
            f"[INFO] Student ADR pinned to the teacher's: starting_adr_increments="
            f"{start}, enable_adr_advancement=False "
            f"(from {sidecar_path(teacher_ckpt_path)})"
        )
    else:
        # Only a task-stated start_at_max_adr lifts the start past the
        # teacher's level: say so, the student is not at the teacher's
        # curriculum position.
        print(
            f"[INFO] Student ADR: the task's start_at_max_adr lifts the start to max, "
            f"starting_adr_increments={start}, past the teacher's level {teacher_level} "
            f"(from {sidecar_path(teacher_ckpt_path)}); enable_adr_advancement=False"
        )
    return start


def pin_student_adr(
    env_cfg: AdrEnvCfg | ProgramEnvCfg, teacher_ckpt_path: str, env_hydra_args: Sequence[str]
) -> None:
    """Freeze a distillation student's curriculum; must run before its env is built.

    A run that states its own start (``explicit_adr_start``) is held at it, its teacher's
    sidecar unread: the BC warm-start stages run a reposing teacher at their recipe's ADR
    step. Any other student is pinned to its teacher's level (``pin_env_adr_to_teacher``).
    Advancement goes off either way: a student climbing its own curriculum imitates its
    teacher where the teacher never trained.

    Raises:
        ValueError: the run states ``enable_adr_advancement``, which the pin owns, or
            ``start_at_max_adr`` differs from the value the task states; without a stated
            start, see ``pin_env_adr_to_teacher``.
        FileNotFoundError: see ``pin_env_adr_to_teacher``.
    """
    advancement = _override(env_hydra_args, ADR_ADVANCEMENT_OVERRIDE)
    if advancement is not None:
        raise ValueError(
            f"{advancement}: a distillation student never advances ADR, its pin turns "
            f"advancement off — remove {ADR_ADVANCEMENT_OVERRIDE} from the run"
        )
    if explicit_adr_start(env_hydra_args) is None:
        pin_env_adr_to_teacher(env_cfg, teacher_ckpt_path)
        return
    _check_max_start_flag(env_cfg)
    env_cfg.enable_adr_advancement = False
    if env_cfg.start_at_max_adr:
        # resolve_adr_start lifts the start at the build: the run does not train where it says.
        print(
            f"[INFO] Student ADR: the task's start_at_max_adr lifts the run's stated start "
            f"{env_cfg.starting_adr_increments} to max, starting_adr_increments="
            f"{env_cfg.num_adr_increments}, enable_adr_advancement=False (the teacher "
            "checkpoint's level is not read)"
        )
    else:
        print(
            f"[INFO] Student ADR held at the run's stated start: starting_adr_increments="
            f"{env_cfg.starting_adr_increments}, enable_adr_advancement=False (the teacher "
            "checkpoint's level is not read)"
        )


def replay_adr_pin(level: int) -> list[str]:
    """The env tokens that hold a replayed run's curriculum at ``level``, frozen.

    Training's student pin (``pin_env_adr_to_teacher``) is a cfg write, absent from the
    run's ``env_hydra_args.txt``, so a host that rebuilds the run's env appends these after
    the run's own tokens: the max-start flag cleared, so neither validation nor runtime
    assembly replaces the level with max, then the level with advancement off.
    """
    return [
        f"{MAX_START_OVERRIDE}=False",
        f"{ADR_START_OVERRIDE}={level}",
        f"{ADR_ADVANCEMENT_OVERRIDE}=False",
    ]


def check_replay_adr_pin(cfg: ProgramEnvCfg, level: int, source: str) -> None:
    """Refuse a replayed env cfg that does not hold the ADR pin of ``replay_adr_pin(level)``.

    Run on the built env's cfg, after its ADR resolution; ``source`` names where the level
    came from (a sidecar, or a host's explicit override).

    Raises:
        ValueError: ``level`` lies outside the cfg's curriculum, the start is not ``level``,
            advancement is on, or ``start_at_max_adr`` is set.
    """
    # The pin's tokens skip validate_program_cfg's range check on a host that never runs it.
    if not 0 <= level <= cfg.num_adr_increments:
        raise ValueError(
            f"the replayed ADR level {level} ({source}) lies outside this env's curriculum "
            f"0..{cfg.num_adr_increments}"
        )
    if cfg.starting_adr_increments != level or cfg.enable_adr_advancement or cfg.start_at_max_adr:
        raise ValueError(
            f"the replayed env cfg is off the ADR pin at level {level} ({source}): "
            f"starting_adr_increments={cfg.starting_adr_increments}, enable_adr_advancement="
            f"{cfg.enable_adr_advancement}, start_at_max_adr={cfg.start_at_max_adr}"
        )


def explicit_adr_start(env_hydra_args: Sequence[str]) -> str | None:
    """The run's own ``env.starting_adr_increments`` override, if it states one.

    A DAgger run that spells out its curriculum start is held there, not at
    its teacher's level (``pin_student_adr``): the adept BC warm-start stages
    run a reposing teacher at their recipe's ADR step.

    Returns:
        The ``key=value`` token, or ``None`` when the run leaves the start to
        the teacher pin.
    """
    return _override(env_hydra_args, ADR_START_OVERRIDE)


def _override(env_hydra_args: Sequence[str], key: str) -> str | None:
    """The run's ``key=value`` token for ``key`` in any Hydra spelling, or ``None``."""
    for token in env_hydra_args:
        token_key, separator, _value = token.partition("=")
        if separator and token_key.lstrip("+~") == key:
            return token
    return None
