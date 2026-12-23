# Command reference

Dex has two launchers, both importable without the simulator:
[`dextrah.training.launch`](../../src/dextrah/training/launch.py) renders and runs
training recipes, and [`dextrah.deployment.launch`](../../src/dextrah/deployment/launch.py)
resolves a trained run and starts its deployment. The simulator entry points
they drive, `scripts/rl/train.py` and `scripts/rl/play.py`, take dex-rl's
training and playback flags plus Isaac Lab's launcher flags.

The [cheat sheet](cheat-sheet.md) collects the common command sequences.

## Training launcher

| Option | Purpose |
|--------|---------|
| `--recipe_yaml`, `--num_gpus` | the recipe to run and the GPU count (per node) |
| `--smoke` | 2 iterations, 48 environments, W&B off, on this machine |
| `--local` | run on this machine instead of submitting |
| `--dry-run` | print the commands, run nothing |
| `--stage` | run one stage of a `stages:` recipe |
| `--retries` | restart a crashed run from its newest complete checkpoint |
| `--profile`, `--workflow_name`, `--pool`, `--memory` | cluster submission: site profile, name, pool, memory |
| `--seeds`, `--pbt` | several jobs, a population |

Arguments after `--` pass through to `scripts/rl/train.py` verbatim and win
over the recipe. The help below is generated from the launcher's parser when
this site is built.

::::{dropdown} `python -m dextrah.training.launch --help`
```{literalinclude} generated/launch-help.txt
:language: text
```
::::

## Deploy launcher

| Option | Purpose |
|--------|---------|
| `--config` | the machine YAML |
| `--print-plan` | resolve the run, print every child command, launch nothing |
| `--seed`, `--lockstep` | sim plant seed (default: the run's training seed) and pacing |
| `--num_episodes`, `--num_ticks` | stop the sim plant or the robot process after N |
| `--mock` | robot process with zeroed policy actions |
| `--gui` | open the sim plant's viewport |
| `--process` | run exactly one of the machine's processes |

::::{dropdown} `python -m dextrah.deployment.launch --help`
```{literalinclude} generated/deploy-help.txt
:language: text
```
::::

## Machine YAML keys

A machine YAML states `wandb` (the run), `plant`, `device`, `robot_shm`,
`cameras` and `bind_address`, the interface every socket of the deployment
binds. `cache_root` points run resolution at a local directory of runs instead
of W&B, and `cell` names the robot's profile, held against the run's plan
before anything starts. The sim plant draws a foveated run's instruction with
each episode. The launcher refuses a key outside its known set by name
([`program/launch.py`](../../src/dextrah/deployment/program/launch.py)), and
[DEPLOYMENT.md](../../src/dextrah/deployment/DEPLOYMENT.md) documents each one.

## Training and playback

`scripts/rl/train.py` and `scripts/rl/play.py` parse dex-rl's flags (DexRL's
command reference documents them) with two Dex additions to playback: `--wandb_run` replays a run's task,
checkpoint, environment arguments and ADR level, and `--adr_level` overrides
that level. Isaac Lab adds its launcher flags, `--viz` among them.
[Training workflows](reference-training.md) and [evaluation](reference-evaluation.md) cover both scripts.
