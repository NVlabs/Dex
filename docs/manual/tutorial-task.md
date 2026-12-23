# Add a task

You have run shipped tasks end to end, on the physics and renderer you chose
([Change physics and rendering](tutorial-backends.md)); this page writes a new one.

A new Dex task is mostly assembly: a configuration that selects a program
builder and its parts, a registration, an agent YAML and a recipe. This page
lists the files in the order you write them, using the Rizon-Sharpa lift as the
model. [The program quick start](../../docs/program_env_quickstart.md) is the
detailed companion to this page.

## 1. Pick the robot by its cell

Every robot is one row in the robots index,
[`ROBOT_CELLS`](../../src/dextrah/robots/__init__.py), keyed by its profile name.
A cell ([`cell.py`](../../src/dextrah/robots/cell.py)) holds the profile, the
articulation, the base, one hand rig per arm, the cameras and the table world.
A task takes its profile and articulation from the cell:

```python
profile_cfg = RIZON_SHARPA_CELL.profile_cfg
robot_cfg = RIZON_SHARPA_CELL.robot_cfg.replace(prim_path=...)
```

Program builders find the rest (hand PCA basis, contacts, cameras, table world)
through the index, so each fact about a robot has one source. A part a robot
lacks is `None` with its reason. [Add a robot](tutorial-robot.md) covers a new
cell, and [Add a sensor](tutorial-sensor.md) a new sensor node.

## 2. Write the task configuration

A task lives in `src/dextrah/envs/<robot>/<family>/`. Its configuration is a
`ProgramEnvCfg` subclass
([`program_env_cfg.py`](../../src/dextrah/envs/rizon_sharpa/lift/program_env_cfg.py)
for the RS lift) that sets every required field and names its builder:

- simulation timing, episode length and environment count;
- the goal, objects, spawn and table records;
- the curriculum (`num_adr_increments`, `success_for_adr`, the ADR patience
  `min_steps_for_dr_change`) and the physics randomization, declared as data
  by `physics_dr()`;
- `obs_layouts()`: the ordered channels of each network role;
- `PROGRAM`, the registered builder, and `program_inputs()`, its arguments.

Students subclass the teacher's configuration and add cameras. Undeclared
fields are refused, so a typo fails at launch rather than being ignored.

## 3. Reuse a program builder, or compose one

A builder in `src/dextrah/tasks/` wires the shared parts:
[`lift.py`](../../src/dextrah/tasks/lift.py) connects the curriculum, the scene,
robot sensing, the wrench node, the fabric action, the success chain and the
rewards. Most new tasks reuse a builder with different inputs. A new family
writes its own builder from the same parts, registers it with
`@register_program_builder("<name>")`
([`registry.py`](../../src/dextrah/program/registry.py)), and adds its graph's
node set to `PROGRAM_NODES` in the program contract
([`contract.py`](../../src/dextrah/program/contract.py)).

## 4. Declare how it deploys

The task class declares `deployment_plan`, or `NO_DEPLOY` when it reads
privileged state no robot has. Declaring neither is refused
([`deploy.py`](../../src/dextrah/program/deploy.py)). The lift teacher declares
`NO_DEPLOY`; its stereo student declares the standard robot plan
([`deploy_plan.py`](../../src/dextrah/tasks/deploy_plan.py)). With a plan, the
student deploys as in [Zero-code deployment](tutorial-deploy.md), with no
further code.

## 5. Register it

`gym_setup.py` lists the task ids in `TASKS`, each with its configuration class
and agent YAML, and calls `register_program_tasks(TASKS)`; the module is listed
in `PROGRAM_TASK_MODULES` ([`envs/__init__.py`](../../src/dextrah/envs/__init__.py)).
Ids end in `-Program` by convention, and an id two modules declare is refused.

## 6. Write the agent YAML and the recipe

The agent YAML beside the task holds the network and the algorithm in dex-rl's
format: observation groups, the policy's observation specs with `???` shapes
that dex-rl fills from the built environment, the networks and `algo_cfg`. The
recipe under `configs/train/<family>/` says what to run: algorithm, task, agent
YAML, environment count and `wandb_project: ???`. See
[Run a shipped recipe](tutorial-recipe.md) for its keys.

## 7. Check it

Smoke the recipe before anything longer:

```bash
python -m dextrah.training.launch --smoke --num_gpus 1 \
  --recipe_yaml configs/train/lift/rizon_sharpa_lift_teacher.yaml
```

Pin the new recipe's observation groups to its layout table in
`tests/program/test_recipes.py`, as the shipped recipes are: dex-rl sizes the
named channels from the environment but does not compare their order with the
task's table.

Next: [Add a robot](tutorial-robot.md) adds a cell of your own for a task to
pick.
