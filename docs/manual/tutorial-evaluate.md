# Evaluate a checkpoint

[Run a shipped recipe](tutorial-recipe.md) left you a run, on W&B or under
`logs/dex_rl/`; this page plays it.

`scripts/rl/play.py` rolls a trained policy out in simulation. The policy comes
from the run's saved configuration, and the environment is the task's current
defaults with the run's saved overrides; given a run, it also fetches the run's
artifacts (checkpoint, task, environment arguments and trained ADR level) for
you.

## Play a run

```bash
python scripts/rl/play.py --wandb_run "name:<entity>/<project>/<run name>" \
  --num_envs 4 --num_episodes 10 --track in_success_region
```

`--wandb_run` takes `name:<entity>/<project>/<name>` or
`id:<entity>/<project>/runs/<id>`. Dex training logs under the `--wandb_entity` the launch passes after `--`, else
`WANDB_ENTITY` (on OSMO, the site profile's `wandb_entity`), else your W&B default
entity; name the entity the run logged to. The task, the checkpoint, the environment
overrides the run trained with and the checkpoint's trained ADR level all come
from the run's artifacts, read from the local `wandb_downloads/` cache first
and W&B on a miss. The algorithm, network and cameras come from the run's saved
`dex_rl_exp.yaml`.

`--track in_success_region` reports that info key over the evaluated episodes.
`--adr_level <n>` evaluates at another curriculum level; a distillation
student replays held at its trained level, as it trained.

## Play a local checkpoint

Without a run record, name the task and the checkpoint:

```bash
python scripts/rl/play.py --task Dextrah-KukaAllegro-Pose-Lift-Program \
  --checkpoint logs/dex_rl/<run>/nn/<checkpoint>.pth \
  --num_envs 4 --num_episodes 10 --track in_success_region
```

The policy comes from the run's saved configuration (`configs/` beside `nn/`;
keep it when you move a run), and `--task` names the task. The environment is
the task's current defaults with the run's saved overrides applied again, so a
default changed since training applies here too. Your `env.*` overrides apply on
top, for example `env.starting_adr_increments=<n>` for the curriculum level.

## Watch it

Runs are headless. `--viz kit` opens the Isaac Sim viewport. Setting both
`--num_episodes 0` and `--max_steps 0` plays until you close the window, and is
refused without a viewer:

```bash
python scripts/rl/play.py --wandb_run "name:<entity>/<project>/<run name>" \
  --num_envs 16 --num_episodes 0 --max_steps 0 --viz kit
```

Camera-based students render every environment's cameras, so use fewer
environments (`--num_envs 16`) than for a teacher.

## Evaluate during training

A run can pause at fixed intervals to evaluate its current policy with
exploration off, logging the results under `Eval/` next to the training
metrics and, optionally, recording a viewport or the policy's own camera
inputs as video. It is opt-in, configured in the agent YAML's `evaluation:`
block; [periodic in-distribution evaluation](reference-training.md#periodic-in-distribution-evaluation)
documents the keys.

Next: [Launch on a cluster](tutorial-scale.md) submits recipes to a cluster.
