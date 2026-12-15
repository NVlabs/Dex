r"""Evaluate a dex_rl-trained policy on a dextrah task.

Algorithm (ppo/dagger) and config are auto-detected from the
checkpoint's saved ``configs/dex_rl_exp.yaml``.

Usage:
    # Everything from the run: task, checkpoint, the training env args, and
    # the checkpoint's trained ADR level.
    python scripts/rl/play.py \
        --wandb_run "name:<entity>/<project>/<run name>" \
        --num_envs 4 --track in_success_region

    # Explicit: the run supplies the policy, you supply the world.
    python scripts/rl/play.py \
        --task Dextrah-KukaAllegro-Pose-Lift-Program \
        --checkpoint logs/.../nn/best_checkpoint.pth \
        --num_envs 4 --track in_success_region
"""

# Runtime bootstrap must precede task/config imports that can load native USD.
# ruff: noqa: E402

from __future__ import annotations

import sys

from dextrah.training.simulation_runtime import SimulationRuntime

# A Kit replay must start Kit before task imports load the pip OpenUSD library.
# SimulationRuntime re-execs that case; OVRTX stays in this Kit-free process.
simulation_runtime = SimulationRuntime()

from dex_rl.utils.compat import patch_scipy

patch_scipy()

from dex_rl.utils.dex_rl_cfg import merge_task_overrides, task_override_tokens
from dex_rl.utils.launch import (
    add_camera_arg,
    build_play_parser,
    prepare_play_args,
    validate_play_limits,
)
from isaaclab.app import add_launcher_args

from dextrah.deployment.artifacts import (
    bind_checkpoint_trees,
    resolve_from_cache,
    resolve_from_wandb,
    student_replay_adr_level,
)
from dextrah.deployment.checkpoint_metadata import load_alongside, sidecar_path
from dextrah.envs import list_tasks
from dextrah.training.teacher_adr import (
    ADR_START_OVERRIDE,
    check_replay_adr_pin,
    replay_adr_pin,
)

# Restrict --task to dextrah-registered tasks before resolving the runtime.
parser = build_play_parser(description="Evaluate a dex_rl policy")
for a in parser._actions:
    if "--task" in a.option_strings:
        a.choices = list_tasks()
        break
parser.add_argument(
    "--wandb_run",
    type=str,
    default=None,
    help="Wandb run ref (name:entity/project/name or "
    "id:entity/project/runs/id): task, checkpoint, the "
    "run's env hydra args, and the trained ADR level "
    "all come from the run's artifacts, so playback "
    "reproduces the training env. Unlike --checkpoint "
    "wandb:..., which resolves only the policy and "
    "leaves task and env overrides to you.",
)
parser.add_argument(
    "--adr_level",
    type=int,
    default=None,
    help="With --wandb_run: force the evaluation ADR level. "
    "By default the checkpoint sidecar's trained level "
    "is appended LAST to the env overrides (winning "
    "over any trailing env token, so evaluation "
    "reproduces the trained curriculum position) — "
    "this flag is the explicit way to override it; a "
    "trailing env.starting_adr_increments is rejected. "
    "A distillation student also replays as it "
    "trained, advancement off and start_at_max_adr "
    "cleared, so a trailing token for those is "
    "rejected too. "
    "Without --wandb_run there is no sidecar: pass "
    "env.starting_adr_increments=<n> directly instead.",
)
add_launcher_args(parser)
add_camera_arg(parser)
args_cli, extra_args = parser.parse_known_args()

# ── Resolve run artifacts (before Isaac Lab starts) ──
# Same dispatch as deploy: local wandb_downloads cache first, live wandb on a
# miss. The run's artifacts are the source of truth
# for task, checkpoint, and the training env args; the checkpoint-metadata
# sidecar supplies the trained ADR level (appended last, so evaluation
# reproduces the curriculum position the checkpoint was saved at). A distillation
# student is pinned there as training held it, advancement off.
student_adr_level = None
if args_cli.wandb_run is not None:
    for flag in ("task", "checkpoint"):
        if getattr(args_cli, flag) is not None:
            parser.error(
                f"--{flag} cannot be combined with --wandb_run: the run's "
                f"artifacts are authoritative. To play a checkpoint outside "
                f"its run config, use --checkpoint with an explicit --task."
            )
    if args_cli.best:
        parser.error(
            "--best cannot be combined with --wandb_run (the run's "
            "deployable checkpoint is selected by the artifact resolver). "
            "Use --checkpoint wandb:...#best instead."
        )
    resolved = resolve_from_cache(args_cli.wandb_run)
    if resolved is None:
        print(f"Cache miss, resolving from wandb: {args_cli.wandb_run}")
        resolved = resolve_from_wandb(args_cli.wandb_run)
    args_cli.task = resolved.task
    print(f"Task from run: {args_cli.task}")
    args_cli.checkpoint = resolved.checkpoint
    print(f"Checkpoint: {args_cli.checkpoint}")

    try:
        student_adr_level = student_replay_adr_level(resolved, args_cli.adr_level)
    except (FileNotFoundError, ValueError) as exc:
        sys.exit(f"{exc} — force a level explicitly with --adr_level.")
    if student_adr_level is not None:
        adr_pin = replay_adr_pin(student_adr_level)
        print(f"Distillation student: ADR held at {student_adr_level}, advancement off")
    elif args_cli.adr_level is not None:
        adr_pin = [f"{ADR_START_OVERRIDE}={args_cli.adr_level}"]
        print(f"ADR level from CLI: {args_cli.adr_level}")
    else:
        meta = load_alongside(args_cli.checkpoint)
        if meta is None or meta.adr_level is None:
            sys.exit(
                f"No checkpoint-metadata sidecar with an ADR level found for "
                f"{args_cli.checkpoint} — the trained curriculum position "
                f"cannot be reproduced. Force a level explicitly with "
                f"--adr_level."
            )
        adr_level = int(round(meta.adr_level))
        adr_pin = [f"{ADR_START_OVERRIDE}={adr_level}"]
        print(f"ADR level from checkpoint metadata: {adr_level}")

    # The ADR pin is appended last (last-wins), so a trailing env override of
    # a field it sets would be silently outranked — reject it and point at the
    # explicit override channel.
    pinned_keys = {token.partition("=")[0] for token in adr_pin}
    outranked = [t for t in extra_args if t.partition("=")[0] in pinned_keys]
    if outranked:
        parser.error(
            f"{outranked} cannot be overridden via a trailing env token with "
            f"--wandb_run (the checkpoint's trained ADR state "
            f"{adr_pin} is appended last and would win). Use --adr_level for "
            f"the level."
        )

    # Last-wins: the run's saved env args are the defaults, CLI overrides
    # follow, the trained ADR state goes last.
    extra_args = resolved.env_hydra_args + extra_args + adr_pin
    print("final combined env overrides:")
    for i, token in enumerate(extra_args):
        print(f"  {i}) {token}")
elif args_cli.adr_level is not None:
    parser.error(
        "--adr_level requires --wandb_run; pass env.starting_adr_increments=<n> directly instead."
    )

validate_play_limits(args_cli)
prepare_play_args(args_cli)

# The loaded run distinguishes task selectors from training-only scalar keys.
task_tokens = task_override_tokens(args_cli._run_cfg, extra_args)
non_env_tokens = [
    t for t in extra_args if t not in task_tokens and (not t.startswith("env.") or "=" not in t)
]
if non_env_tokens:
    parser.error(
        f"unsupported environment override(s): {non_env_tokens} — only "
        f"'env.*=value' overrides and task selectors such as 'renderer=NAME' are accepted."
    )

sys.argv = [sys.argv[0]]

# Resolve the task config before choosing a runtime. The policy and simulation
# modules are imported only after that runtime has started.
from dex_rl.utils.dex_rl_cfg import apply_overrides
from dex_rl.utils.env import (
    apply_env_block,
    parse_isaac_env_cfg,
)

from dextrah.envs import register_task

register_task(args_cli.task)


def main() -> None:
    task_id = args_cli.task
    num_envs = args_cli.num_envs
    device = getattr(args_cli, "device", "cuda")
    run_cfg = args_cli._run_cfg

    bind_checkpoint_trees(task_id, run_cfg, args_cli.checkpoint, robot=False)

    # Obs groups: PPO teacher uses its full obs at eval time.
    obs_groups = run_cfg.get("obs_groups")
    policy_role = "policy"
    if args_cli._algorithm == "ppo" and obs_groups and "teacher" in obs_groups:
        obs_groups = dict(obs_groups)
        obs_groups["obs"] = obs_groups["teacher"]
        policy_role = "teacher"

    # Env: restore saved settings, apply CLI overrides, wrap.
    task_tokens = task_override_tokens(run_cfg, extra_args)
    env_cfg = parse_isaac_env_cfg(
        task_id,
        device=device,
        num_envs=num_envs,
        task_overrides=merge_task_overrides(run_cfg.get("task_overrides"), task_tokens),
    )
    apply_env_block(env_cfg, run_cfg.get("env"))
    apply_overrides(env_cfg, extra_args, "env")
    simulation_runtime.launch(env_cfg, args_cli)

    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    from dex_rl.utils.env import TrainingEnv, detect_dims
    from dex_rl.utils.logger import print_architecture
    from dex_rl.utils.play import interactive_viewers, print_header, print_summary, run_evaluation
    from dex_rl.utils.policy_player import PolicyPlayer

    from dextrah.envs.program_env_cfg import validate_program_cfg
    from dextrah.training.dex_rl_artifacts import (
        check_built_checkpoint_contracts,
        check_checkpoint_obs_layouts,
    )

    check_checkpoint_obs_layouts(env_cfg, teacher=None, resume=None, policy=args_cli.checkpoint)
    # As training does: every problem named before the env is built.
    validate_program_cfg(env_cfg)
    env = gym.make(task_id, cfg=env_cfg)
    simulation_runtime.callback(env.close)
    check_built_checkpoint_contracts(
        env.unwrapped,
        teacher=None,
        resume=None,
        policy=args_cli.checkpoint,
        init_components=("policy",),
        obs_groups=obs_groups,
        policy_role=policy_role,
    )
    if student_adr_level is not None:
        if args_cli.adr_level is not None:
            source = "--adr_level"
        else:
            source = f"the sidecar {sidecar_path(args_cli.checkpoint)}"
        check_replay_adr_pin(env.unwrapped.cfg, student_adr_level, source)
    # Rendering removes closed viewers from the live list. Keep the initial set
    # so closing the last window ends playback rather than turning it headless.
    visualizers = interactive_viewers(
        env.unwrapped.sim.visualizers, kit_has_gui=env.unwrapped.sim.has_gui
    )
    if args_cli.num_episodes == 0 and args_cli.max_steps == 0 and not visualizers:
        raise ValueError(
            "Unbounded playback requires an interactive viewer; set --num_episodes or --max_steps"
        )

    def should_continue() -> bool:
        return any(not viz.is_closed and viz.is_running() for viz in visualizers)

    obs_dim, act_dim, _ = detect_dims(env, obs_groups)
    # Policy.
    player = PolicyPlayer(args_cli.checkpoint, run_cfg, device=device, num_envs=num_envs)
    wrapped = TrainingEnv(
        env,
        obs_groups=obs_groups,
        clip_obs=player.runtime.clip_observations,
        clip_actions=run_cfg.get("clip_actions"),
        pack_policy_obs=run_cfg.get("pack_policy_obs", False),
    )

    print_header(args_cli.checkpoint, task_id, num_envs, obs_dim, act_dim, args_cli.num_episodes)
    print_architecture(player.policy, num_envs=num_envs, obs_dim=obs_dim, act_dim=act_dim)

    returns, sum_extras, step = run_evaluation(
        player.runtime,
        wrapped,
        num_envs=num_envs,
        device=device,
        num_episodes=args_cli.num_episodes,
        max_steps=args_cli.max_steps,
        track_keys=args_cli.track,
        should_continue=should_continue if visualizers else None,
    )
    print_summary(returns, sum_extras, step)


if __name__ == "__main__":
    with simulation_runtime:
        main()
