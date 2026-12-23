# Zero-code deployment

[Teacher to student](tutorial-chain.md) left you a Kuka-Allegro stereo
student's run; this page deploys it.

A trained Dex student deploys from its run. You write no export script, no
observation code and no glue between the policy and the robot process: a
machine YAML names the run, and one command rebuilds the trained program and
starts it against a plant.

## What the training run already recorded

A task declares how it deploys: the processes that run on the robot side and
the ports between them, or `NO_DEPLOY`. Teachers read privileged simulator
state and declare none; all six student tasks (the `*_distill_*` recipes) declare
a plan with a policy process and a fabric process. Reposing policies and
post-training chains declare none. At the start of
training the run writes, next to its checkpoints
([saved artifacts](reference-training.md#saved-artifacts)):

- `deployment_plan.json`: each robot-side process, its nodes, and the shape and
  dtype of every port, with the digest of the declaration it came from;
- the deployment manifest and the environment arguments the run trained with.

Every checkpoint then gets a metadata sidecar beside it, recording its trained
ADR level.

That record is the deployment. [`ProgramRobotHost`](../../src/dextrah/deployment/program/host.py)
rebuilds the program's deployable nodes from it without the simulator, refuses a
plan whose digest is not the running declaration's or that lacks a shape or
dtype for any port ([`schema.py`](../../src/dextrah/deployment/program/schema.py)),
and captures each control tick as a CUDA graph.

## Write the machine YAML

The YAML holds machine facts only: which run, which plant, which device and
which shared-memory region. Copy the template into `configs/local/`, which git
ignores, so an edited tracked file never blocks a later cluster submission:

```bash
mkdir -p configs/local
cp configs/deploy/program_ka_sim.yaml configs/local/deploy.yaml
```

The KA template serves both KA students. For the three RS students, copy
`configs/deploy/program_rs_sim.yaml`; for the visuotactile student, uncomment
the copy's `tactile:` block. No Droid template ships: use the KA one as a starting
point with `cell: droid_fr3`. Both templates default to the W&B project
`dextrah-unified`; set it to the project holding your run.

In the copy, name the run. For a W&B run, set `wandb.run` (a run id or display
name) and `wandb.project`, and `wandb.entity`. For a run on
this machine, set `cache_root: logs/dex_rl` and `wandb.run` to the run's
directory name; `wandb.entity` is still required (resolution refuses `???`
before it reads `cache_root`). The template's `cell: kuka_allegro` must match the run's robot.
A relative `cache_root` resolves from the checkout. Only program-environment
runs deploy from this tree; a run of the removed graph environment needs its
recorded source revision.

## Check the plan, then run it

```bash
python -m dextrah.deployment.launch --config configs/local/deploy.yaml --print-plan --seed 42
```

`--print-plan` resolves the run (from `cache_root`, else W&B), refuses any
missing artifact, binds the run's [asset trees](reference-assets.md) (a cold cache
downloads them without a token),
and prints the child commands without starting them. Then
start the sim plant and the robot process:

```bash
python -m dextrah.deployment.launch --config configs/local/deploy.yaml \
  --num_episodes 20 --seed 42 --lockstep step
```

`--lockstep step` makes the sim plant wait for each robot command;
`--num_episodes` and `--num_ticks` bound the run; `--gui` opens the sim plant's
viewport. `--seed` fixes the simulator seed. Without it the launcher uses the
run's recorded training seed and refuses a run that has none, which is every
run of a shipped recipe: they train with `seed: -1`, a fresh random seed each
launch. So both commands above pass `--seed`.

## The plant is a replaceable part

The sim plant builds the student's scene from the run's asset trees. Add a `viser:`
block to the machine YAML to launch the browser observer (install the `viser` extra).
Keys, cameras, feeds and TacMap are covered in
[DEPLOYMENT.md](../../src/dextrah/deployment/DEPLOYMENT.md); see the
[RS deployment example](../program_env_quickstart.md#5-deploy).

The robot process does not simulate anything. It reads robot state and writes
joint commands only through the plant's shared-memory protocol
([`Plant`](../../src/dextrah/deployment/program/robot_loop.py)), and reads cameras
through the feeds the plan names. The sim plant
([`sim_worker.py`](../../src/dextrah/deployment/program/sim_worker.py)) serves that
protocol from Isaac Lab, and it is the plant this release ships. A plant for a
physical robot implements the same protocol; nothing on the policy side is
written for either. Camera feeds bind the same way:
`cameras: {}` reads the sim plant's camera shared memory, while
`cameras: {left: 5580, right: 5581}` binds each recorded camera of the KA cell
to an external stream. A publisher sends the two-part header and RGB message at
the image size the run recorded. A Rizon-Sharpa student's stereo keys are `left`
and `center`, and its cell is `rizon4s_sharpa`.

[Architecture](architecture.md) explains how one declaration becomes both
builds. That completes the shipped-recipe path. Next:
[Change physics and rendering](tutorial-backends.md) starts making it your own.
