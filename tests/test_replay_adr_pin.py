"""A replayed distillation student runs at its checkpoint sidecar's ADR level with advancement
off, as training held it, on every host that rebuilds its env: play and the program sim
worker. Training's pin is a cfg write the run's ``env_hydra_args.txt`` does not
record, so each host re-pins from the sidecar through one shared token set and refuses a cfg
whose build would move it (Kit-free: the env build's ADR resolution is ``resolve_adr_start``)."""

import ast
import re
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import pytest

import dextrah.envs
from dextrah.deployment import artifacts
from dextrah.deployment.artifacts import (
    ResolvedArtifacts,
    student_replay_adr_level,
)
from dextrah.deployment.checkpoint_metadata import CheckpointMetadata, load_alongside, sidecar_path
from dextrah.envs.program_env_cfg import ProgramEnvCfg, resolve_adr_start
from dextrah.training import teacher_adr
from dextrah.training.teacher_adr import check_replay_adr_pin, replay_adr_pin

STUDENT = "Dextrah-KukaAllegro-Pose-Lift-Distill-Program"
TEACHER_LEVEL = 5
REPO = Path(__file__).resolve().parents[1]
PLAY = REPO / "scripts/rl/play.py"


def fresh() -> ProgramEnvCfg:
    dextrah.envs.register_task(STUDENT)
    return gym.spec(STUDENT).kwargs["env_cfg_entry_point"]()


def replay_cfg(tokens: list[str]) -> ProgramEnvCfg:
    """Replay saved tokens through the Hydra path used by play."""
    from isaaclab_tasks.utils.hydra import resolve_task_config

    dextrah.envs.register_task(STUDENT)
    return resolve_task_config(STUDENT, None, overrides=tokens)[0]


def built(cfg: ProgramEnvCfg) -> tuple[int, bool]:
    """The (start, advancement) the env build leaves: it resolves the start with no checkpoint."""
    resolve_adr_start(cfg, None)
    return cfg.starting_adr_increments, cfg.enable_adr_advancement


def run(
    tmp_path: Path, mode: str = "dagger", level: float | None = TEACHER_LEVEL
) -> ResolvedArtifacts:
    checkpoint = str(tmp_path / "nn" / "last.pth")
    Path(checkpoint).parent.mkdir(parents=True, exist_ok=True)
    if level is not None:
        CheckpointMetadata(adr_level=level).save(sidecar_path(checkpoint))
    return ResolvedArtifacts(
        mode=mode,
        checkpoint=checkpoint,
        checkpoint_metadata=None,
        deployment_plan=None,
        env_hydra_args=["env.cameras.left.img_width=80"],
        task=STUDENT,
        agent_cfg_path=str(tmp_path / "dex_rl_exp.yaml"),
        save_dir=str(tmp_path),
    )


def test_the_task_advances_its_curriculum_by_default():
    """The premise: a student cfg left alone climbs from its start, so a replay must freeze it."""
    cfg = fresh()
    assert cfg.enable_adr_advancement is True
    assert 0 <= TEACHER_LEVEL < cfg.num_adr_increments


def test_student_level_is_the_checkpoint_sidecars_or_the_hosts_explicit_one(tmp_path):
    student = run(tmp_path)
    assert student_replay_adr_level(student, None) == TEACHER_LEVEL
    assert student_replay_adr_level(student, 9) == 9
    assert student_replay_adr_level(replace(student, mode="ppo"), None) is None


def test_a_student_without_a_sidecar_level_fails_naming_the_artifact(tmp_path):
    student = run(tmp_path, level=None)
    with pytest.raises(FileNotFoundError, match=re.escape(sidecar_path(student.checkpoint))):
        student_replay_adr_level(student, None)
    CheckpointMetadata().save(sidecar_path(student.checkpoint))
    with pytest.raises(ValueError, match="carries no adr_level"):
        student_replay_adr_level(student, None)


def test_the_pin_survives_the_build_over_the_student_flag(tmp_path):
    """A recorded max-start override cannot move replay off the sidecar's frozen level."""
    student = run(tmp_path)
    tokens = [*student.env_hydra_args, "env.start_at_max_adr=True"]
    assert built(replay_cfg(tokens)) == (fresh().num_adr_increments, True)
    level = student_replay_adr_level(student, None)
    cfg = replay_cfg([*tokens, *replay_adr_pin(level)])
    assert built(cfg) == (TEACHER_LEVEL, False)
    check_replay_adr_pin(cfg, level, sidecar_path(student.checkpoint))


@pytest.mark.parametrize(
    "field, value",
    [
        ("enable_adr_advancement", True),
        ("start_at_max_adr", True),
        ("starting_adr_increments", TEACHER_LEVEL + 1),
    ],
)
def test_the_check_refuses_a_cfg_off_the_pin(field, value):
    cfg = replay_cfg(replay_adr_pin(TEACHER_LEVEL))
    setattr(cfg, field, value)
    with pytest.raises(
        ValueError, match=rf"off the ADR pin at level {TEACHER_LEVEL} \(/run/last_meta.pkl\)"
    ):
        check_replay_adr_pin(cfg, TEACHER_LEVEL, "/run/last_meta.pkl")


def test_the_check_refuses_a_level_outside_the_curriculum():
    level = fresh().num_adr_increments + 1
    cfg = replay_cfg(replay_adr_pin(level))
    with pytest.raises(ValueError, match=rf"ADR level {level} \(--adr\) lies outside"):
        check_replay_adr_pin(cfg, level, "--adr")


def _play_wandb_block() -> ast.If:
    return next(
        node
        for node in ast.parse(PLAY.read_text()).body
        if isinstance(node, ast.If) and ast.unparse(node.test) == "args_cli.wandb_run is not None"
    )


def play_tokens(
    resolved: ResolvedArtifacts, cli_tokens: list[str], adr_level: int | None = None
) -> dict[str, object]:
    """Run play's ``--wandb_run`` resolution on ``resolved``; the namespace it leaves."""

    def error(message: str) -> None:
        raise ValueError(message)

    namespace = {
        **vars(artifacts),
        **vars(teacher_adr),
        "sys": sys,
        "load_alongside": load_alongside,
        "args_cli": SimpleNamespace(
            wandb_run="name:e/p/student",
            task=None,
            checkpoint=None,
            best=False,
            adr_level=adr_level,
        ),
        "parser": SimpleNamespace(error=error),
        "extra_args": list(cli_tokens),
        "resolve_from_cache": lambda ref: resolved,
    }
    block = _play_wandb_block()
    exec(compile(ast.Module(body=[block], type_ignores=[]), str(PLAY), "exec"), namespace)
    return namespace


def test_play_replays_a_student_at_its_sidecar_level_frozen(tmp_path):
    student = run(tmp_path)
    namespace = play_tokens(student, ["env.episode_length_s=10.0"])
    assert namespace["student_adr_level"] == TEACHER_LEVEL
    cfg = replay_cfg(namespace["extra_args"])
    assert cfg.cameras["left"].img_width == 80
    assert cfg.episode_length_s == 10.0
    assert built(cfg) == (TEACHER_LEVEL, False)
    assert play_tokens(student, [], adr_level=7)["student_adr_level"] == 7


def test_play_keeps_a_ppo_runs_level_only_replay(tmp_path):
    teacher = run(tmp_path, mode="ppo")
    namespace = play_tokens(teacher, [])
    assert namespace["student_adr_level"] is None
    assert namespace["extra_args"][-1] == f"env.starting_adr_increments={TEACHER_LEVEL}"
    assert built(replay_cfg(namespace["extra_args"])) == (TEACHER_LEVEL, True)


@pytest.mark.parametrize(
    "token",
    [
        "env.starting_adr_increments=3",
        "env.enable_adr_advancement=True",
        "env.start_at_max_adr=True",
    ],
)
def test_play_refuses_a_trailing_token_the_student_pin_outranks(tmp_path, token):
    with pytest.raises(ValueError, match=re.escape(token.partition("=")[0])):
        play_tokens(run(tmp_path), [token])


def _calls(tree: ast.AST, name: str) -> list[ast.Call]:
    """Every call in ``tree`` to a function named ``name`` (``f()`` or ``m.f()``)."""
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and ast.unparse(node.func).rpartition(".")[2] == name
    ]


def _assigned_from(tree: ast.AST, call: ast.Call) -> str:
    """The name the statement holding ``call`` assigns its value to."""
    (target,) = next(
        node.targets
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign) and any(sub is call for sub in ast.walk(node.value))
    )
    return ast.unparse(target)


def test_play_checks_the_built_env_against_the_pin():
    """Play is Isaac-bound, so the pin is checked at the source: after the env is built (a later
    line than ``gym.make``), the check reads that env's cfg and the level the shared student
    reader returned."""
    module = ast.parse(PLAY.read_text())
    body = next(
        node
        for node in ast.walk(module)
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    (make,) = _calls(body, "make")
    (check,) = _calls(body, "check_replay_adr_pin")
    (reader,) = _calls(module, "student_replay_adr_level")
    env = _assigned_from(body, make)
    assert check.lineno > make.lineno
    assert ast.unparse(check.args[0]) in (f"{env}.cfg", f"{env}.unwrapped.cfg")
    assert ast.unparse(check.args[1]) == _assigned_from(module, reader)


def test_play_exits_naming_the_sidecar_and_the_level_flag_for_a_student_without_one(tmp_path):
    student = run(tmp_path, level=None)
    with pytest.raises(
        SystemExit, match=re.escape(sidecar_path(student.checkpoint)) + ".*--adr_level"
    ):
        play_tokens(student, [])
