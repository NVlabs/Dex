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

## Pick a capability

| Capability | Tutorial | Result you can check |
|------------|----------|----------------------|
| Recipes and the launcher | [Run a shipped recipe](tutorial-recipe.md) | the rendered training command, a smoke run and a run directory |
| Evaluation from the run record | [Evaluate a checkpoint](tutorial-evaluate.md) | a played policy with tracked success |
| Zero-code deployment | [Zero-code deployment](tutorial-deploy.md) | a printed plan, then a student driving the sim plant |
| Teacher to student | [Teacher to student](tutorial-chain.md) | a stereo student trained from your lift teacher |
| ADEPT training | [Pre-train, post-train, distill](tutorial-adept.md) | a perceptive FMB student distilled from a post-trained reposing policy |
| FOVI-Dex training | [Foveated perceptive RL](tutorial-fovidex.md) | a foveated camera policy trained in one stage, played and deployed in the sim plant |
| Task assembly | [Add a task](tutorial-task.md) | a new task that smokes like a shipped one |
| Robots as cells | [Add a robot](tutorial-robot.md) | a new cell the cell tests accept |
| Sensors as nodes | [Add a sensor](tutorial-sensor.md) | a source node a student's layout can name |
| Physics and rendering backends | [Change physics and rendering](tutorial-backends.md) | the same task on Newton |
| Cluster runs and DexScale | [Launch at scale](tutorial-scale.md) | a printed cluster submission |

## Follow the path

1. [Run a shipped recipe](tutorial-recipe.md), then
   [evaluate it](tutorial-evaluate.md).
2. [Distill a student](tutorial-chain.md) from your teacher and
   [deploy it](tutorial-deploy.md).
3. [Train with ADEPT](tutorial-adept.md): pre-train reposing, post-train an FMB
   insertion teacher, then distill a perceptive student.
4. [Train with FOVI-Dex](tutorial-fovidex.md): learn the instructed clutter
   lift from a foveated camera in one stage, with no teacher.
5. [Change the backend](tutorial-backends.md) or
   [add a task](tutorial-task.md) of your own.
6. [Launch at scale](tutorial-scale.md) when a recipe is ready for its full
   budget.

[Architecture](architecture.md) explains what the tutorials build on, and the
[cheat sheet](cheat-sheet.md) keeps the commands in one place.
