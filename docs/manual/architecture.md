# Architecture

Dex has one environment stack. A task is a **program**: nodes of the
`dex_tensors` engine wired into one graph. A generic Isaac Lab environment
drives any program for training, and the deployment host rebuilds the same
program on the robot side. This page explains the pieces in the order a run
meets them.

```{figure} /assets/diagrams/program-to-deployment.svg
:alt: One task program feeds two builds. Training runs every node, privileged ones included, inside Isaac Lab. Deployment builds the deployable nodes for each robot process from the plan the training run recorded.
:figclass: dex-diagram

One declaration, two builds.
```

## The engine: a pull graph

[`dex_tensors.engine`](../../src/dex_tensors/engine/__init__.py) is a small,
generic compute-graph library that ships in this repository. A node takes its
inputs as constructor arguments, which are the outputs of other nodes, so the
wiring is fixed when the graph is built and checked when it is finalized
([`_graph.py`](../../src/dex_tensors/engine/_graph.py)): there is no run-time
edge inference. A node that reads the simulator declares `requires_env = True`.

Execution follows four rules, stated in that module:

- **Transitions are stepped, never scheduled.** Only an explicit `step()` runs
  a progressive, stateful node such as a clock or a curriculum.
- **Syncs are refreshed lazily.** A node marked dirty recomputes on the first
  read that finds it dirty.
- **Reads never transition state.** Reading an observation twice gives the same
  value and moves nothing forward.
- **Dirty is cache invalidation only.** A write propagates through memoized
  nodes and stops at progressive state.

So the graph computes what is pulled, once per change. A
[`Program`](../../src/dex_tensors/engine/_program.py) binds a finalized graph to
named entry points (`pre_physics_step`, `get_observations`, `get_rewards`, …),
which is the interface the environment calls.

## Tasks: programs assembled from parts

A task family's program is a builder in `src/dextrah/tasks/`. The lift program
([`lift.py`](../../src/dextrah/tasks/lift.py)) wires, in order, a curriculum, the
scene (the shared robot rig, then object and table), robot sensing, the wrench
node, the fabric action, the success chain and the rewards. Those parts live
beside it and are shared: insertion, reposing and the other families reuse the
same rig, sensing, fabric and success parts instead of copying them.

The task's configuration is a `ProgramEnvCfg` subclass under
`src/dextrah/envs/<robot>/<task>/`. It selects the builder (`PROGRAM`), the
arguments it needs (`program_inputs()`), the observation layouts and the
physics randomization as data. The robot comes from its **cell** in the robots
index, [`ROBOT_CELLS`](../../src/dextrah/robots/__init__.py): profile,
articulation, hands, cameras and table world, looked up by profile name. Three
cells ship: `kuka_allegro`, `rizon4s_sharpa` and `droid_fr3`.

[`DexProgramEnv`](../../src/dextrah/envs/dex_program_env.py) is the Isaac Lab
environment that drives any of them. Its action space comes from the robot
profile's action layout; it then builds the program before Isaac Lab
initializes, runs one dry cycle, and takes its observation spaces from what the
program produced.

[Add a task](tutorial-task.md) walks through the files a new task needs.

## Observation layouts

An observation layout names and orders every channel a network role (`policy`,
`critic`, a student's `teacher`) consumes. A checkpoint's sidecar records the
structure the run trained on: the ordered channels with their shapes, dtypes
and coordinate meanings. Before weights load, every consumed role must match
that record
([`check_built_checkpoint_contracts`](../../src/dextrah/training/dex_rl_artifacts.py)),
so a checkpoint cannot be loaded into an environment whose observations mean
something else.

## Deployment plans

A task declares how it deploys: the robot-side processes, the nodes each one
runs, and the ports between them, or `NO_DEPLOY` for a teacher that reads
privileged simulator state. A deploy build constructs a process's member nodes
for real and every other node inert, so the process's part of the graph wires
exactly as in training. Its cut inputs (joint state, camera frames) are filled
from transport.

Training writes `deployment_plan.json` at the start of the run. The deployment
host ([`host.py`](../../src/dextrah/deployment/program/host.py)) verifies the
plan's digest against the task's declaration, checks every port's shape and
dtype ([`schema.py`](../../src/dextrah/deployment/program/schema.py)), and
captures each control tick as a CUDA graph with `capture_tick`
([`_capture.py`](../../src/dex_tensors/engine/_capture.py)). Rewards and
terminations never run there. The robot process exchanges robot state and
commands with its plant through shared memory, and its camera and tactile feeds
follow the plan. [Zero-code deployment](tutorial-deploy.md) shows
it end to end.

## Failing before the run

Problems surface at launch, not hours into a run:

- [`ProgramEnvCfg`](../../src/dextrah/envs/program_env_cfg.py) refuses an
  undeclared field, so a misspelled `env.<key>=…` override fails at launch.
- `validate_program_cfg`, in the same module, checks a task configuration
  before the environment is built: missing fields are reported first, on
  their own; once none is missing, every problem with the observation tables,
  ranges, ADR tables and physics randomization comes in one message.
- A recipe's `???` values must be filled at launch; training refuses to start
  and names the first one left unset
  ([`refuse_required_markers`](../../src/dextrah/training/stage_source.py)).

## Replaying a run

A run's saved configuration is the source of truth for everything after
training. `scripts/rl/play.py --wandb_run …` takes the task, checkpoint,
environment arguments and the checkpoint's trained ADR level from the run's
artifacts ([`play.py`](../../scripts/rl/play.py)), and deployment reads the same
record. [Evaluate a checkpoint](tutorial-evaluate.md) uses it.

## Where things live

| Path | Holds |
|------|-------|
| `src/dex_tensors/engine/` | the graph engine: nodes, `Program`, capture, deploy builds |
| `src/dextrah/program/` | shared program names, deployment plan declarations |
| `src/dextrah/nodes/` | the node library |
| `src/dextrah/tasks/` | program builders and the parts they share |
| `src/dextrah/robots/` | robot profiles and cells |
| `src/dextrah/envs/` | `DexProgramEnv`, task configs, registrations, agent YAMLs |
| `src/dextrah/training/` | the recipe launcher, PBT and evaluation video |
| `src/dextrah/deployment/` | the deploy launcher, robot host and sim plant |
| `scripts/rl/` | `train.py` and `play.py`, the simulator entry points |
| `configs/train/` | training recipes, one folder per task family |
| `configs/deploy/` | deploy machine YAMLs |

## Fabric controller timing

Program tasks derive the monolithic Fabric timing from their policy period through
`global_fabric_timing` in `src/dextrah/nodes/fabric.py`.
The shared time dilation is 2 and the maximum integration step is 1/60 s:
`N = ceil(2 * policy_period / (1/60))`, with each step covering
`2 * policy_period / N` seconds of curve time. A 60 Hz policy therefore takes
two integrations of 1/60 s. Dilation describes curve time, not physical robot speed.
