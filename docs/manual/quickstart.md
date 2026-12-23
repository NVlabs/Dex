# Quickstart

This page takes a shipped recipe from a fresh installation to a trained policy
you can play and deploy. It uses the Kuka-Allegro lift teacher; every other
recipe in `configs/train/` runs the same way.

You need a completed [installation](installation.md), one NVIDIA GPU and, for
the training run in step 3 and the playback in step 4, a W&B login
(`wandb login`). The smoke run in step 1 needs no W&B account.

## Check the installation

```bash
python -m dextrah.training.launch --smoke --num_gpus 1 \
  --recipe_yaml configs/train/lift/kuka_allegro_lift_teacher.yaml
```

`--smoke` runs any recipe on this machine for 2 iterations at 48 environments
with W&B off. It reads the recipe's published asset trees like any run, so it
also checks asset downloads and the cache. Runs are headless; add `-- --viz kit` at
the end to open a window.

## See what a run will do

Every launch renders the recipe into one `scripts/rl/train.py` command.
`--dry-run` prints it and starts nothing:

```bash
python -m dextrah.training.launch --dry-run --local --num_gpus 1 \
  --recipe_yaml configs/train/lift/kuka_allegro_lift_teacher.yaml \
  -- --wandb_project=<project>
```

Tokens after `--` are appended to the command and win over the recipe:
training flags take dashes (`--wandb_project=...`), Hydra overrides do not
(`env.*`, `algo_cfg.*`). [Configuration](configuration.md) explains the rules.

## Train the teacher

```bash
python -m dextrah.training.launch --local --num_gpus 1 \
  --recipe_yaml configs/train/lift/kuka_allegro_lift_teacher.yaml \
  -- --wandb_project=<project>
```

The shipped recipe is sized for 4 GPUs: `--num_gpus 4` runs
`torch.distributed` with `num_envs` per process. The run writes
`logs/dex_rl/<experiment>_<timestamp>/`: checkpoints under `nn/`, the resolved
configuration under `configs/`, and the files deployment reads
([saved artifacts](reference-training.md#saved-artifacts)). A cluster
submission drops `--local` and adds `--profile`, `--workflow_name` and
`--memory`; [Launch on a cluster](tutorial-scale.md#submit-a-recipe-to-osmo)
shows the complete command.

## Play the policy

```bash
python scripts/rl/play.py --wandb_run "name:<entity>/<project>/<run name>" \
  --num_envs 16 --num_episodes 10
```

The task, checkpoint, environment arguments and trained ADR level come from the
run. [Evaluate a checkpoint](tutorial-evaluate.md) covers local checkpoints and
tracked success.

## Deploy a student

A teacher reads privileged simulator state, so it declares no deployment plan.
Its stereo student does: distill one ([Teacher to student](tutorial-chain.md)),
then deploy it in the sim plant with a machine YAML and one command
([Zero-code deployment](tutorial-deploy.md)).
