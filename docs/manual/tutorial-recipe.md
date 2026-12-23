# Run a shipped recipe

The first tutorial needs only the [installation](installation.md) and the
quickstart's smoke run ([before you begin](tutorials.md#before-you-begin)).

Every Dex training run starts from a recipe: a literal YAML file under
`configs/train/` that names the task, the agent YAML and the run's settings.
The recipe launcher renders it into one `scripts/rl/train.py` command and runs
it on this machine or submits it to a cluster. To change an experiment, edit a
recipe or add one; nothing is merged or substituted behind it.

## Read a recipe

The Kuka-Allegro lift teacher,
[`kuka_allegro_lift_teacher.yaml`](../../configs/train/lift/kuka_allegro_lift_teacher.yaml),
has the shape every recipe shares (its header comments left out):

```yaml
assets:
  distillation_textures: hf://datasets/nvidia/dex-assets@fd90da618d15ea2616a479e769b6102d497f3ced/textures/distillation_textures
  kuka_allegro_usd: hf://datasets/nvidia/dex-assets@fd90da618d15ea2616a479e769b6102d497f3ced/robots/kuka_allegro_usd
  scene_objects: hf://datasets/nvidia/dex-assets@fd90da618d15ea2616a479e769b6102d497f3ced/objects/scene_objects
  visdex_objects: hf://datasets/nvidia/dex-assets@fd90da618d15ea2616a479e769b6102d497f3ced/objects/visdex_objects
algorithm: ppo
task: Dextrah-KukaAllegro-Pose-Lift-Program
config_path: src/dextrah/envs/kuka_allegro/lift/agents/dex_rl_ppo_cfg.yaml
num_envs: 4096
seed: -1
wandb_project: ???
experiment_name: ka_lift_program_teacher
hydra_args: {}
```

`assets:` pins each published asset tree the run reads to a dataset commit.
The other top-level keys become training flags in order (`--algorithm=ppo`,
…); `hydra_args` holds dotted Hydra overrides. A value of `???` is required at
launch: training refuses to start until a trailing argument fills it, which is
how every launch chooses its W&B project and every student its teacher.

Recipes live in one folder per task family: `lift/`, `insertion/` and
`cspace_reposing/`, named `<robot>_<family>_<variant>.yaml`.
The [recipe reference](reference-recipes.md#schema) is the full schema.

## Print the command it runs

```bash
python -m dextrah.training.launch --dry-run --local --num_gpus 1 \
  --recipe_yaml configs/train/lift/rizon_sharpa_lift_teacher.yaml \
  -- --wandb_project=<project>
```

`--dry-run` prints the rendered `train.py` command, including the
`--asset_tree` flags rendered from the recipe's `assets:` pins, and starts
nothing.

## Smoke it, then run it

```bash
python -m dextrah.training.launch --smoke --num_gpus 1 \
  --recipe_yaml configs/train/lift/rizon_sharpa_lift_teacher.yaml
```

`--smoke` runs any recipe locally at 2 iterations and 48 environments with
W&B off. It shrinks the minibatch-like keys the agent YAML declares to match,
so the update path runs too. Then train for real:

```bash
python -m dextrah.training.launch --local --num_gpus 1 \
  --recipe_yaml configs/train/lift/rizon_sharpa_lift_teacher.yaml \
  -- --wandb_project=<project>
```

`--num_gpus` above 1 runs `torch.distributed` with one process per GPU;
`num_envs` stays per process. Most shipped recipes are sized for 4 GPUs; the
PhysX reposing PBT populations take 8 per policy.

## Change one run from the command line

Everything after `--` is appended after the recipe's tokens and wins by coming
last:

```bash
python -m dextrah.training.launch --local --num_gpus 1 \
  --recipe_yaml configs/train/lift/rizon_sharpa_lift_teacher.yaml \
  -- --wandb_project=<project> --seed=7 env.goal.tolerance=0.05 algo_cfg.num_updates=2000
```

[Configuration](configuration.md) covers which keys exist and what is refused.

## Resume a run

`--resume` continues a run from its own checkpoint with its full training state;
`--init_policy_ckpt` starts a new run from another run's weights. Both take a
local path or a `wandb:` reference:

```bash
python -m dextrah.training.launch --local --num_gpus 1 \
  --recipe_yaml configs/train/lift/rizon_sharpa_lift_teacher.yaml \
  -- --wandb_project=<project> --resume=logs/dex_rl/<run>/nn/<checkpoint>.pth
```

## What a run writes

A local run writes `logs/dex_rl/<experiment>_<timestamp>/`: checkpoints under
`nn/` with their metadata sidecars, the resolved configurations under
`configs/` (`dex_rl_exp.yaml` among them), the environment overrides, and, for
a task that declares one, the deployment plan.
[Saved artifacts](reference-training.md#saved-artifacts) lists every file.

Next: [play the checkpoint](tutorial-evaluate.md).
