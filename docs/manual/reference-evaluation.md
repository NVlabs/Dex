# Evaluation and replay

Replaying a trained run with `scripts/rl/play.py`, and what play and deployment read from it.

## Evaluation

Algorithm (ppo/dagger) and cameras are auto-detected from
`dex_rl_exp.yaml` saved with the checkpoint.

`train.py` and `play.py` both accept dex-rl's boolean `--enable_cameras` flag. Select a
renderer separately with an Isaac Lab task token, for example
`--enable_cameras renderer=isaacsim_rtx` or `renderer=newton_renderer`.
The task must declare the requested preset; Isaac Lab validates the token.
Dextrah's `rtx` and `isaacsim_rtx` presets both use Isaac Sim RTX with the default
task's DLAA settings. Training records task selectors in `task_overrides` in
`dex_rl_exp.yaml`; playback and `--resume` restore them and the recorded `env`
settings, with this launch's overrides taking precedence. Playback accepts
environment overrides and task selectors; training-only scalar overrides are
rejected. `--resume` requires the checkpoint's recorded `dex_rl_exp.yaml`;
preserve the run's `configs/` and `nn/` layout when relocating a checkpoint.
Distributed training loads the record
on rank zero and broadcasts it before environment construction.
This selection is independent of stage reuse and does not require
dex-scale's Isaac Lab patch.

```bash
# Everything from the run: task,
# checkpoint, the training env args, and the checkpoint's trained ADR level
# (sidecar; override with --adr_level). Trailing env.* overrides still win,
# except over the ADR fields the run pins: a distillation student replays held
# at that level with advancement off, as it trained, and a trailing token for
# those fields is refused.
python scripts/rl/play.py \
    --wandb_run "name:<entity>/<project>/<run name>" \
    --num_envs 4 --num_episodes 10 \
    --track in_success_region

# Local checkpoint (explicit: the run supplies the policy, you supply the world)
python scripts/rl/play.py \
    --task Dextrah-KukaAllegro-Pose-Lift-Program \
    --checkpoint logs/dex_rl/<run>/nn/<checkpoint>.pth \
    --num_envs 4 --num_episodes 10 \
    --track in_success_region

# Wandb checkpoint
python scripts/rl/play.py \
    --task Dextrah-KukaAllegro-Pose-Lift-Program \
    --checkpoint wandb:<entity>/<project>/<RUN_ID> \
    --num_envs 4 --num_episodes 10
```

### Newton reposing population

Use the [standard PBT launcher](reference-physics.md#newton-reposing-pbt)
for the eight-policy Kuka-Allegro reposing population on Newton. Pool, GPU count and shared
storage are submission arguments; the recipe sets 4096 environments/GPU, and
its agent yaml the update budget.

### Interactive Newton playback

Use this same entry point for Newton rollouts; no task-specific rollout loop is
needed. Run it in the installed environment ([README.md, Installation](../../README.md#installation))
with a GPU and an X display. For a local Rizon-Sharpa reposing checkpoint trained at ADR 0:

```bash
DISPLAY=:1 python scripts/rl/play.py \
    --task Dextrah-RizonSharpa-Cspace-Reposing-Gravity-Anneal-Program \
    --checkpoint /path/to/run/nn/checkpoint.pth \
    --gpu 0 --num_envs 9 --max_visible_envs 9 --viz newton_gl \
    --num_episodes 0 --max_steps 0 \
    physics=newton_mjwarp \
    env.starting_adr_increments=0 env.enable_adr_advancement=false
```

Both limits set to zero keep interactive playback running until the viewer is
closed. Keep `configs/dex_rl_exp.yaml` beside `nn/`; the saved policy and physics
settings are restored. Set the ADR level to the checkpoint's trained level
(ADR 0 has initial zero gravity for this task). With `--wandb_run`, use
`--adr_level` instead, or let the checkpoint metadata supply it.

If Newton rejects malformed authored rendering normals in a robot USD, use a
validated visual-only derivative through
`env.robot_cfg.spawn.usd_path=/path/to/robot.usdc`. Verify that only the invalid
normals changed, preserving geometry, joints, mass and collision attributes.
This is an asset correction, not a separate playback implementation.

## Robot deployment

The single-process robot loop (`dextrah.deployment.launch` + the program robot
host — see `src/dextrah/deployment/README.md`) deploys dex_rl checkpoints
through the capture-ready `DexRLPolicyDriver`
(`src/dextrah/deployment/policy_driver.py`). `launch.py` reads the run's
training clock from its `deployment_manifest.yaml` (written by `train.py`
beside `dex_rl_exp.yaml` and `deployment_plan.json`) and refuses a run
without it.

## Architecture notes

- `dex_rl_exp.yaml` is the single source of truth for evaluation and
  deployment — algorithm, policy config, normalizer settings, obs groups
  all flow from this file.
- `deployment_plan.json` is exported at training start; the robot host
  rebuilds the plan's robot processes from it and the run's
  `env_hydra_args.txt` at deploy.
