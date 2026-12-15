# Cheat sheet

The commands of a Dex day, with the Kuka-Allegro lift as the example. Replace
`<…>` with your values. [Reference](reference.md) lists every launcher option.

## Train

```bash
# Check an installation or a recipe: 2 iterations, 48 environments, W&B off
python -m dextrah.training.launch --smoke --num_gpus 1 \
  --recipe_yaml configs/train/lift/kuka_allegro_lift_teacher.yaml

# Print the training command a recipe renders, starting nothing
python -m dextrah.training.launch --dry-run --local --num_gpus 1 \
  --recipe_yaml configs/train/lift/kuka_allegro_lift_teacher.yaml \
  -- --wandb_project=<project>

# Train on this machine
python -m dextrah.training.launch --local --num_gpus 4 \
  --recipe_yaml configs/train/lift/kuka_allegro_lift_teacher.yaml \
  -- --wandb_project=<project>

# Distill a stereo student from a teacher run
python -m dextrah.training.launch --local --num_gpus 4 \
  --recipe_yaml configs/train/lift/kuka_allegro_lift_distill_stereo.yaml \
  -- --wandb_project=<project> --teacher_ckpt=wandb:<entity>/<project>/<teacher-run-id>

# Same teacher on Newton physics
python -m dextrah.training.launch --local --num_gpus 4 \
  --recipe_yaml configs/train/lift/kuka_allegro_lift_teacher_newton.yaml \
  -- --wandb_project=<project>
```

## Evaluate

```bash
# Replay a run: task, checkpoint, env arguments and ADR level from the run
python scripts/rl/play.py --wandb_run "name:<entity>/<project>/<run name>" \
  --num_envs 4 --num_episodes 10 --track in_success_region

# A local checkpoint
python scripts/rl/play.py --task Dextrah-KukaAllegro-Pose-Lift-Program \
  --checkpoint logs/dex_rl/<run>/nn/<checkpoint>.pth --num_envs 4 --num_episodes 10
```

## Deploy

```bash
# A machine YAML of your own, from the template
mkdir -p configs/local
cp configs/deploy/program_ka_sim.yaml configs/local/deploy.yaml
# set wandb.entity and wandb.run in the copy (and cache_root for a local run)

# Resolve the run and print the processes, launching nothing
python -m dextrah.deployment.launch --config configs/local/deploy.yaml --print-plan --seed 42

# Sim plant and robot process, seeded and in lockstep
python -m dextrah.deployment.launch --config configs/local/deploy.yaml \
  --num_episodes 20 --seed 42 --lockstep step
```

## Overrides after `--`

| Token | Example |
|-------|---------|
| training flag | `--seed=7`, `--no-wandb`, `--viz kit` |
| task field | `env.table.max_trans=0.02` |
| algorithm | `algo_cfg.num_updates=2000` |
| physics, rendering | `physics=newton_mjwarp`, `renderer=newton_renderer` |
| resume this run | `--resume=logs/dex_rl/<run>/nn/<checkpoint>.pth` |
| warm-start a new run | `--init_policy_ckpt=wandb:<entity>/<project>/<run-id>` |

## Where a run writes

| Path | Holds |
|------|-------|
| `logs/dex_rl/<experiment>_<timestamp>/nn/` | checkpoints and their metadata sidecars |
| `…/configs/` | `dex_rl_exp.yaml`, `agent_cfg.yaml`, `env_cfg.yaml` |
| `…/deployment_plan.json` | the deployment plan, for a task that declares one |
| `wandb_downloads/` | runs resolved from W&B by play and deploy |
