# Dex tutorials

Each tutorial takes one Dex capability from a shipped recipe or template to a
result you can check: a run directory, a played policy, a printed deployment
plan. Commands start from the `dex` checkout with the installation's
environment active.

## Before you begin

Complete the [installation](installation.md) and the [quickstart](quickstart.md)
smoke run. Training and playback need an NVIDIA GPU and Isaac Lab. Training
logs to W&B by default; pass `--no-wandb` after `--` to run without it (smoke
runs already do).

The bounded commands in these tutorials exercise the workflow. They do not
reproduce the shipped recipes' full training budgets or the recorded policies
on the [home page](index.md).

<a id="pick-a-capability"></a>

## Follow the path

The tutorials form one path, and each page starts from what the one before it
left you with. The first group trains a shipped recipe, scales it on a cluster
and on DexScale, and deploys its student; the second makes the simulator, the
task, the robot and the sensors your own; the third follows the methods from
the papers.

### Train with a shipped recipe

| Step | Tutorial | Result you can check |
|------|----------|----------------------|
| 1 | [Run a shipped recipe](tutorial-recipe.md) | the rendered training command, a smoke run and a run directory |
| 2 | [Evaluate a checkpoint](tutorial-evaluate.md) | a played policy with tracked success |
| 3 | [Launch on a cluster](tutorial-scale.md) | a printed cluster submission |
| 4 | [Scale with DexScale](tutorial-dexscale.md) | the `task_args` and asset trees DexScale reads from a recipe |
| 5 | [Teacher to student](tutorial-chain.md) | a stereo student trained from your lift teacher |
| 6 | [Zero-code deployment](tutorial-deploy.md) | a printed plan, then a student driving the sim plant |

### Make it your own

| Step | Tutorial | Result you can check |
|------|----------|----------------------|
| 7 | [Change physics and rendering](tutorial-backends.md) | the same task on Newton |
| 8 | [Add a task](tutorial-task.md) | a new task that smokes like a shipped one |
| 9 | [Add a robot](tutorial-robot.md) | a new cell the cell tests accept |
| 10 | [Add a sensor](tutorial-sensor.md) | a source node a student's layout can name |

### Methods from the papers

| Step | Tutorial | Result you can check |
|------|----------|----------------------|
| 11 | [ADEPT: pre-train, post-train, distill](tutorial-adept.md) | a perceptive FMB student distilled from a post-trained reposing policy |
| 12 | [FOVI-Dex: foveated perceptive RL](tutorial-fovidex.md) | a foveated camera policy trained in one stage, played and deployed in the sim plant |

[Architecture](architecture.md) explains what the tutorials build on, and the
[cheat sheet](cheat-sheet.md) keeps the commands in one place.
