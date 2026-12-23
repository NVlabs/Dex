# Scale with DexScale

[Launch on a cluster](tutorial-scale.md) printed a cluster submission for a
recipe. In a job Dex's launcher submits, each training process runs its own
environments and its own learning loop. DexScale runs simulation and learning
as separate processes that you place and manage independently, and it lets you
change an experiment while it runs.

## What is different about DexScale

DexScale describes itself as a disaggregated, live-editable framework for
continual robot learning at scale. It separates simulation, GPU experience
storage and learning. Persistent simulation workers collect experience into
shared GPU storage; learners read it, update the algorithm and publish
weights back to the workers. Workers and learners can run on different GPUs,
and simulator processes stay available between jobs.

Because the parts are separate, a running experiment can change:

- edit supported learning settings between updates while the collectors,
  replay and learner allocations stay in place (with a fixed set of learners);
- replace a collector with revised task or reward code while its learner and
  replay remain available;
- feed one learning policy from several compatible tasks, each worker with its
  own physics and camera-renderer selection;
- train across nodes, and grow or shrink a supported learner cohort on the
  elastic execution path.

DexRL is the learning library on both sides. Dex trains its recipes with
DexRL, and DexRL is DexScale's default learning integration: DexScale hosts
compatible DexRL algorithms in its learner processes and owns their placement,
transport and lifetimes. DexScale does not depend on Dex; Dex supplies the
tasks.

[DexScale's architecture](https://nvlabs.github.io/DexScale/overview/architecture/)
explains where each piece of state lives.

## When to choose it

Choose DexScale when the experiment itself is what you want to work on:
separate GPUs for simulation and learning, workers that persist between jobs,
settings or reward code that change while training continues, several tasks
feeding one policy, or a learner cohort that grows and shrinks.

A cluster job is enough when you want a shipped recipe to run as it is.
The recipe launcher submits the recipe you smoked locally, and it also runs
what DexScale's Dex integration does not take: `stages:` recipes (DexScale
takes a flat, single-stage recipe), population-based-training recipes and
recipes that need mounts.

## How a recipe stage reaches DexScale

A DexScale experiment is a Python config that names the task, the learner and
rollout, the GPU layout and the Dex and fabrics-sim checkouts its workers use.
DexScale's Dex integration reads one Dex recipe stage into it:
`recipe_task_args` turns the stage's algorithm settings and environment
overrides into the experiment's `task_args`, and `recipe_asset_roots` returns
the asset trees the recipe pins. It reads the recipe with Dex's own recipe
parser, so the recipe is not copied and gains no DexScale keys. The recipe's
agent YAML (`config_path`) is not carried over: DexScale builds the agent YAML
the task registers, so use a recipe whose agent YAML is that one. The experiment
states its own task, environments per rollout worker, seed and W&B identity,
and a value the recipe leaves `???`, such as `teacher_ckpt`, is stated in its
overrides.

Step 2 of DexScale's
[walkthrough](https://nvlabs.github.io/DexScale/dex-scale/tutorials/04_dextrah_local_training/)
shows the whole experiment config. For a host other than DexScale, Dex's
[stage source](reference-cluster.md#training-a-recipe-stage-on-dex-scale)
resolves a recipe stage through the launcher itself.

## Check what DexScale receives

With DexScale installed ([Add DexScale](installation.md#add-dexscale)), the
walkthrough's own calls read the Kuka-Allegro lift teacher recipe from the
`dex` checkout. They import no simulator and need no GPU:

```python
from dex_scale.integrations.dex import recipe_asset_roots, recipe_task_args

TEACHER = "configs/train/lift/kuka_allegro_lift_teacher.yaml"

print(recipe_task_args(TEACHER, {"algo_cfg.num_updates": 10}))
print(sorted(recipe_asset_roots(TEACHER)))
```

They print the experiment's `task_args`, which are the recipe's algorithm with
the walkthrough's ten-update budget on top, and the names of the asset trees the
recipe pins:

```text
{'algorithm': 'ppo', 'algo_cfg.num_updates': 10}
['distillation_textures', 'kuka_allegro_usd', 'scene_objects', 'visdex_objects']
```

Each tree name maps to a commit-pinned Hugging Face folder, which DexScale
fetches when the experiment launches. This checks how the recipe is read; the
walkthrough then trains it.

## Continue on DexScale's site

DexScale's own tutorials take a Dex task the rest of the way:

- [Train a custom robot task](https://nvlabs.github.io/DexScale/dex-scale/tutorials/04_dextrah_local_training/)
  trains Dex's Kuka-Allegro lift with simulation on one GPU and learning on
  another, then evaluates the checkpoint;
- [Multi-node training](https://nvlabs.github.io/DexScale/dex-scale/tutorials/05_multi_node_training/),
  [training on OSMO](https://nvlabs.github.io/DexScale/dex-scale/tutorials/07_training_on_osmo/)
  and [multi-task training](https://nvlabs.github.io/DexScale/dex-scale/tutorials/08_multi_task_training/)
  take it further;
- [Edit a running experiment](https://nvlabs.github.io/DexScale/dex-scale/tutorials/16_live_experiment/)
  changes a PPO setting while training runs.

When a worker keeps its simulation between jobs, the
[retained-stage reconstruction](reference-cluster.md#retained-stage-reconstruction)
reference covers the limits on rebuilding Dex environments in it.

Next: [Teacher to student](tutorial-chain.md) chains two recipes: a lift
teacher and the stereo student distilled from it.
