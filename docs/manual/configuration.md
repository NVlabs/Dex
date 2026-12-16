# Configuration

A Dex run is configured in three places, each with one job:

| File | Owns | Lives in |
|------|------|----------|
| Task configuration | the environment: scene, robot, curriculum, observations, randomization | `src/dextrah/envs/<robot>/<task>/program_env_cfg.py` |
| Agent YAML | the networks and the algorithm, in dex-rl's format | `src/dextrah/envs/<robot>/<task>/agents/` |
| Recipe | what to run: task, agent YAML, environment count, overrides | `configs/train/<family>/` |

A recipe may change an agent-YAML value but does not restate one, so each value
has one home. Deployment adds a fourth file, the machine YAML in
`configs/deploy/`, which holds machine facts only
([Zero-code deployment](tutorial-deploy.md)).

## Overrides

Tokens after the launcher's `--`, and a recipe's `hydra_args`, change one run:

| Token | Changes |
|-------|---------|
| `--flag=value` | a training flag: `--seed`, `--wandb_project`, `--teacher_ckpt`, `--resume`, … |
| `env.<field>=value` | a task configuration field by its record path, e.g. `env.table.max_trans=0.02` |
| `algo_cfg.<key>=value` | an algorithm setting, e.g. `algo_cfg.num_updates=2000` |
| `policy.<key>=value`, `critic.<key>=value` | the policy's or critic's network fields |
| `physics=…`, `renderer=…` | the simulator backends ([Change physics and rendering](tutorial-backends.md)) |

Later tokens win: argparse takes the last occurrence of a flag and Hydra the
last occurrence of a key, so a trailing token beats the recipe. Training flags
take dashes; Hydra overrides do not.

## What is refused

Dex refuses a configuration it cannot honour instead of running something
else:

- an `env.` field the task configuration does not declare, at launch
  ([`program_env_cfg.py`](../../src/dextrah/envs/program_env_cfg.py));
- an `algo_cfg.` key the algorithm does not read, and an override section the
  agent YAML has no section for (dex-rl);
- a `???` value nobody filled, before training starts;
- a recipe that restates an inherited value inside a stage chain, or sets a
  key the launcher owns (`num_gpus`, `multi_gpu`, …), when it loads.

`validate_program_cfg` checks the whole task configuration before the
environment is built and reports every problem in one message.

## Randomization on a curriculum

A task configuration declares its domain randomization as data, and one
curriculum level widens all of it together
([`curriculum.py`](../../src/dextrah/tasks/curriculum.py)):

- `physics_dr()` names the scene-physics terms: materials, object mass and
  scale, joint friction, armature, stiffness and damping. Each range starts at
  `physics_adr_initial_ranges` and grows to `physics_adr_ranges`.
- `adr_custom_cfg_dict` holds the task's other ranges as
  `group -> parameter -> (start, end)`: state noise and bias, spawn widths,
  external object wrenches, and curriculum-shaped reward weights and fabric
  gains (the gains interpolate log-linearly).
- Camera students also randomize robot, table and fixture materials and
  textures (textures on the same curriculum unless
  `texture_curriculum_full_from_start`), and some tasks the scene's light at
  each reset.

The level runs from 0 to `num_adr_increments`, starting where the task
configuration says (a student can start at its teacher's level); every range is
interpolated between its start and end by the level. At an episode reset the
level rises by one when the mean success exceeds `success_for_adr`, at least
`min_steps_for_dr_change` steps have passed since the last change, and every
GPU of the run is at the same level. A checkpoint records the level it was
trained at, and playback and deployment restore it.

## What a run records

The run writes its resolved configuration next to its checkpoints:
`configs/dex_rl_exp.yaml` (the dex-rl experiment), `configs/agent_cfg.yaml`,
`configs/env_cfg.yaml` and the environment overrides. Playback, resume and
deployment rebuild today's task configuration with the overrides the run
recorded, and an override on their command line still takes precedence.

## Asset trees

Robot, object and scene assets are published Hugging Face dataset trees, pinned
by commit and folder in each recipe's `assets:` block. A cold cache downloads
from the public `nvidia/dex-assets` dataset without a token; `HF_HUB_CACHE` shares a cache and
`HF_HUB_OFFLINE=1` uses a complete cached snapshot. See
[Assets](../../README.md#assets).
