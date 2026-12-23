# AGENTS.md — dex

For contributors and coding agents: architecture, rules and the tests that enforce them, test
commands and compatibility surfaces. Installing, training, playing and deploying are in
[README.md](README.md).

## Project Overview

Dex is a sim-to-real RL training and deployment framework for dexterous robot
manipulation, built on Isaac Lab and PyTorch and trained with dex-rl (a `deps.toml` repo).
Robots and task families (each family's `gym_setup.py` under `src/dextrah/envs/` lists its ids):

- **Kuka-Allegro** — lift teacher and students, cspace reposing (including contact-gated and
  PBT variants) and FMB insertion.
- **Rizon-Sharpa** — lift teacher and camera-rig students, the clutter lift (its state teacher
  and its instructed foveated and fixed-camera tasks, each also with touch), cspace reposing
  and FMB/post-training insertion tasks.
- **Droid FR3** — a Franka FR3 arm with a Robotiq 2F-85 gripper: the lift teacher and its
  stereo DAgger student (`envs/droid/lift/`), a URDF profile in `pose` action mode.

The program environment is the only environment stack.

## Design rules

The design record is `src/dextrah/program/DESIGN.md`; these are its repo-wide
rules, copied word for word: a rule changes in its record entry first, and
`tests/test_design_rules.py` holds this copy equal to it.

- **Deployment is the trained artifact.** A new program task deploys from its run's plan with no robot-runtime code change; a deployment-code change says in the MR why it is essential.
- **One camera wire.** Every robot camera and camera-shaped stream reaches the program host over the two-part header+RGB8 `ZmqFeed` wire by cell camera key; a new sensor uses it unless the MR measures a need it cannot meet.
- **One deploy config per plant.** One sim and one real deploy config per robot.
- **One object per variant.** A variant is its own record holding only its required parameters, held once by its owner; no mode string with mode-specific optional fields.
- **Records validate at construction.** Records validate their own fields in `__post_init__`; nothing waits for sensor setup, `make()` or deploy to fail.
- **Robot facts from the robot.** Robot and camera facts live in the robot package and cell; tasks and deploy configs read them.
- **Existing behaviour holds.** A new task, recipe or sensor leaves existing tasks' behaviour unchanged unless the MR states the change.
- **No compat code.** Old keys fail loud, never translated; the graph env is retired and nothing is mirrored into it.
- **Every backend or a loud refusal.** A recipe runs on every supported physics backend and renderer, or fails loud naming the unsupported one.
- **Generic libraries stay generic.** Generic libraries (`dex_tensors`) carry no consumer or training-methodology fact; a library's pins live in it.
- **Required values are stated.** A required value is stated in the task cfg, physics leaf or recipe and fails naming its key when unset, never a literal node-cfg default, a defaulted cfg read or a `None` a hook fills.

Before editing a file, read the record entries whose `binds:` name it; declare any departure under *Departures from the design record* in the MR description.

## Repo Map

- `deps.toml` — what dextrah runs on beyond this repo (the Isaac Sim stack, the pinned repos,
  the driver minimum, Isaac Lab's public image), which the README's install commands and the
  OSMO job's `src/dextrah/osmo/entry.sh` follow;
  `src/dextrah/deps.py` reads it and `tests/test_deps_toml.py` holds the spelled-out copies equal
  to it ([README.md, Installation](README.md#installation))
- `patches/` — dex's Warp fix, applied by `scripts/apply_isaac_patches.sh` (its `README.md`)
- `src/dex_tensors/` — the graph engine; read its `AGENTS.md` before changing it or
  `tests/dex_tensors/`
- `src/dextrah/` — the package, one line per folder: what belongs there and what does not:
  - `program/` — the cold framework (graph contract, registry, snapshot, plans); no concrete node, no task.
  - `nodes/` — the cold node library: installed code, a change needs a relaunch; no task builder.
  - `tasks/` — the hot subtree a push can replace: task builders and their nodes; cold code never imports it.
  - `envs/` — gym registration, env cfgs and agent YAMLs per robot and family
    (`envs/<robot>/<family>/[<flavour>/]agents/`); no node or task logic.
  - `robots/` — robot profiles, cells and hand models; no task or training code.
  - `geometry/` — pose math and mesh/point queries, which may read scene meshes and object poses;
    no stepping, no nodes.
  - `adr/` — the ADR curriculum, ranges and events; no task's reward or observation code.
  - `physics/` — backend identity and backend-faithful simulator reads; no renderer, no Newton-only code.
  - `compat/` — the Kit-free Isaac Lab stand-ins only; nothing that is not a stand-in.
  - `newton/`, `ovrtx/` — one backend each (physics helpers, renderer adapter, capture); no backend-neutral code.
  - `sensors/` — sensor models, records and sim-sensor adapters; the graph nodes that wrap them live in `nodes/`.
  - `fabric/` — fabric construction, timing, world geometry and capture; no policy or training code.
  - `training/` — recipe launcher, dex-rl artifacts, PBT; no env or node code.
  - `deployment/` — the robot host, viewers and transports against the sim plant;
    robot-host imports are Kit-free; no training code (its `AGENTS.md`).
  - `osmo/` — standalone OSMO submission using `deps.toml` and `configs/osmo/`.
  - `assets/` — asset records, trees and their readers; `paths.py` defines the package roots; no task or node code.
  - `tacmap_sensor/` — vendored Sharpa TacMap code, adapted here for Isaac Lab; upstream portions keep
    their LICENSE and NOTICE.
  - `checkout.py` — the checkout guard: a launch reads only its own checkout's code and configs.
- `configs/train/` — literal yaml training recipes (see its `README.md`)
  - `<task>/` — one folder per env task (`lift/`, `clutter_lift/`, `insertion/`, `cspace_reposing/`): a recipe
    sits in the env-task folder of its `config_path` agent yaml
- `configs/deploy/` — deploy yamls for the sim plant
- `configs/osmo/` — OSMO site profiles
- `scripts/` — diagnostics and tools; `scripts/rl/` — the train/play entry points
- `docs/` — guides; `methods/` — the ADEPT and DextrAH-RGB method guides and their recipe chains
- `tests/` — unit tests, process smokes and parity tests; test commands below.

## Commands

### Testing
```bash
# Default suite: includes GPU tests when CUDA is available; the Newton smoke launches Kit
pytest tests/

# CPU tests only (exclude GPU tests and the Kit-launching smoke)
pytest tests/ -m "not gpu"

# Single file / single test
pytest tests/program/test_action_mapping_hand_absolute.py

# Newton smoke: each program family that runs on Newton builds and steps (GPU, Kit)
pytest tests/program -m gpu -k newton_smoke
```

`pyproject.toml` sets the import path and test root; the README's install puts in the `dev`
extra the suite needs (pytest, ruff). A recipe, agent-yaml or launcher change: run
that recipe's `--smoke` ([README.md, Training](README.md#training)).

Tests that read published assets declare `@pytest.mark.asset_trees("tree_name", ...)`.
They fetch only those trees from the pins in `tests/asset_trees.yaml`, then bind them
before the test. A cold cache downloads from the public `nvidia/dex-assets`
dataset; no token is required. Set `HF_HUB_CACHE` to share the native
Hugging Face cache; prefill each pinned folder at its recorded commit. A complete cached
snapshot can be used with `HF_HUB_OFFLINE=1`. Unmarked unit tests start unbound;
mocked entry-point tests use explicit in-memory stand-ins, never substitute assets
for real simulator probes. To run without published assets, use
`pytest tests/ -m "not gpu and not asset_trees"`.

### Training, play and deployment

- [README.md](README.md) — install, local and cluster training, play and deploy commands.
- [Recipe reference](docs/manual/reference-recipes.md) — recipe schema, overrides, stage
  chains, PBT; [cluster runs](docs/manual/reference-cluster.md) — mounts and retries.
- [Training workflows](docs/manual/reference-training.md) and
  [evaluation](docs/manual/reference-evaluation.md) — the train/play entry points and run artifacts.
- [src/dextrah/deployment/DEPLOYMENT.md](src/dextrah/deployment/DEPLOYMENT.md) — plans,
  hosts, the sim plant and the wire contracts.

Every recipe trains through `scripts/rl/train.py`.

## Architecture

### Robot Abstraction (`robots/`)
- `RobotProfileCfg` (`base.py`): Hydra-serializable config with experiment context
  (`active_arms`, `action_mode`, robot base pose). `RobotProfile(cfg)` is the runtime
  object — copies cfg, caches FK; KA/RS use USD limits/FK, the Droid URDF.
  URDF supplies geometry and collision spheres.
- `ActionLayout` / `ArmActionLayout` via `create_action_layout(profile)`: schema mapping
  the flat `raw_action` tensor to per-arm/per-hand control targets; the `pose_pca`
  `PoseActionTargetsNode` reads its limits from the layout.
- `RobotCellCfg` (`cell.py`): per-arm hand rigs, base kind, cameras, table world;
  `robot_cell(name)` (`robots/__init__.py`, over `ROBOT_CELLS`) indexes the cells by
  profile name.

### Compute graph and environment

Nodes use `dex_tensors.engine` (read `src/dex_tensors/AGENTS.md`). Task builders
compose a `Program`; `DexProgramEnv` is the DirectRLEnv driver. Before construction,
`validate_program_cfg` validates the configuration and `freeze` freezes it.
`finalize_env_cfg` checks that it is a `ProgramEnvCfg`; named observation layouts
bind the agent's channels.

Every node kind declares `requires_env`: deployable nodes run without an Isaac
Lab environment; privileged nodes require one. Shared task parts take their
upstream parts explicitly and register nodes in reset order.

### Deployment (`deployment/`)

Read `src/dextrah/deployment/DEPLOYMENT.md` first. The robot process rebuilds the run's
declared plan Kit-free and runs sensing, `DexRLPolicyDriver` inference and Fabric against the
sim plant over SHM and ZMQ; the real-robot path is not in this tree. The plan rules are the
design record's [Deployment](src/dextrah/program/DESIGN.md#deployment) entries; the run
files deployment reads are under Compatibility surfaces.

### Training (`training/`)

The dex-rl host code: the `dex_rl_*` modules (env resolution, run artifacts), `launch.py`
(the recipe launcher), `pbt/` (population-based training, its `PBT.md`) and `video/`
(evaluation videos).

Cameras render when the resolved env config carries Kit camera sensors or the agent
yaml sets `policy.requires_cameras` (`--enable_cameras` forces them).

**Wandb artifacts per run:**
- `configs/dex_rl_exp.yaml` — the reusable experiment config play, `--resume` and
  deployment load
- `configs/agent_cfg.yaml` — exact resolved training config (W&B `agent.*`)
- `configs/env_cfg.yaml` — full resolved + finalized env config (W&B `env.*`)
- `env_hydra_args.txt` — merged env overrides; deployment reads it back to rebuild the env
- `deployment_manifest.yaml` — the training clock; deployment refuses a run without it
- `deployment_plan.json` — the declared program deployment plan
- `*_meta.pkl` — CheckpointMetadata sidecar per checkpoint (adr_level snapshot; deploy
  seeds `adr_level` from it, and a distillation student pins its ADR to its teacher's
  from it — no default in either)
- the launch recipe and `workspace-snapshot.yaml` (cluster runs: the run's exact code)

Dex-rl snapshots' output-only `runtime` section: [saved artifacts](docs/manual/reference-training.md#saved-artifacts).

**Distillation** (`--teacher_ckpt`, the teacher, the ADR pin to the teacher's level):
[distillation teacher selection](docs/manual/reference-recipes.md#distillation-teacher-selection).

**Distillation RGB augmentation:** a dex-rl vision student's `embedding.augmentation`
block switches `color`, `motion_blur` and `background` one by one (each with `enabled`;
`tests/test_vision_student_agent_cfgs.py` pins every student's switches). Background
replacement pastes VOC images from the `distillation_backgrounds` tree over depth-masked pixels, so
the env exposes a `mask_<side>` in `aux_info` for each `img_<side>` the network reads
(`DepthCameraMaskCfg.threshold_m`); a missing mask or image directory is an error,
never a silent skip (dex-rl's `utils/image_augmentation.py`).

### Env-program stack (`program/`, `nodes/`, `tasks/`)

The node/task map (cold `program/` and `nodes/`, hot `tasks/` crossed by name via `registry.py`):
[file guide](docs/file_guide_for_new_system.txt). [Quick start](docs/program_env_quickstart.md):
robot to deploy. Its rules are the [design record](src/dextrah/program/DESIGN.md)'s
(Design rules above).

#### Defining a task

A task lives in a program-only dir, `src/dextrah/envs/<robot>/<family>/[<flavour>/]`:
`program_env_cfg.py` (its cfg classes), `spec.py` (its immutable facts, mounted-USD factories
and its curricula or a `curricula.py` beside it), `obs_layouts.py` (its layout tables),
`gym_setup.py` (its ids) and `agents/` (its yamls). A
file the tasks of a family share sits at the family level
(`rizon_sharpa/insertion/insertion_base.py`, `insertion/agents/`); a part two families share
sits at the robot level (`<robot>/common.py`). A task that builds on another task imports
that task's dir by name, and `tests/test_program_task_pattern.py` lists each such edge.
Spec types, their derivations and the family constants the builders read are cold, in
`program/specs/`.

`gym_setup.py` declares its ids once, in `TASKS` (`TaskEntry(id, cfg class, agent)`,
`envs/registration.py`), and calls `register_program_tasks(TASKS)`. `PROGRAM_TASK_MODULES`
(`envs/__init__.py`) lists every such module, and `list_tasks()` / `register_task(id)` are
the one index. The cfg states every required value, the ADR patience and physics-DR
initial ranges among them. Recipes stay in `configs/train/` and name the id.
Steps: the quick start's new task checklist.

## Design Principles

Dextrah is a research framework where **correctness in experiments is the #1 priority**.

1. **Simple: short, concise, legible.** Each unit of code does exactly one thing;
   shorter code with fewer branches is easier to audit.
2. **Deployment parity.** The graph is the deployable artifact — everything that exists
   at deployment must be in the graph. The fabric integrates in-graph (`FabricNode`) and
   the plant (the sim worker here, or a robot driver outside this tree) runs PD against its
   joint targets.

## Conventions

- Every Python file is formatted as `ruff format` leaves it, using the `dev` extra's pinned
  ruff in `pyproject.toml`: fix with `uvx ruff@<pin> format .` (or that ruff installed).
  To hide the mechanical reformat in blame,
  run `git config blame.ignoreRevsFile .git-blame-ignore-revs`.
- All tensors are batched: shape `(num_envs, ...)` for parallel environments.
- Unit tests build small `dex_tensors.engine` graphs with mock data. The
  runner is pytest; both `unittest.TestCase` classes and plain pytest tests exist —
  match the file you are editing.
- Robot data lives in `robots/` (profile, cell); URDF geometry via `profile.load_urdf()`.
- Quaternions: Isaac Lab 3.0 state is XYZW — the repo default. fabrics-sim helpers
  (`matrix_to_quaternion`) and viser use WXYZ; convert explicitly at those boundaries and
  suffix ambiguous tensors `_xyzw` / `_wxyz` (see `geometry/transforms.py`,
  `geometry/object_meshes.py`).
- Hot paths: node stage bodies (per step × num_envs in training, per tick on-robot) and
  the deployment tick loop. No per-call allocation, host syncs (`.item()`, `.cpu()`), or
  Python loops over envs there; the policy path must stay CUDA-graph capturable.
- Trace shared edits through affected tasks/recipes and name behavior changes in the
  MR; prefer simpler shapes over avoidable flags/indirection.
- Keep generic env logic free of name-keyed node lookups. Required YAML values are
  `???`, checked at entry; launch wrappers carry no logic, and ADR/PBT state must
  not use `hasattr`/`getattr` fallbacks.

### Config & recipe hygiene

- New agent parameters belong in the agent config that defines them, not `++`
  force-adds from recipes — needing `++` for params you introduced means the
  agent config is missing them. An MR that introduces a new agent config folds
  its recipe-level overrides into that config's defaults.
- A recipe override that restates the value the agent or env config already
  sets is noise — a recipe carries only what the run actually changes.
- A recipe never introduces an env-config key (`+` or `++`): it moves only
  defaults the task cfg declares.
- Own each knob default once; derived RND/PBT/SAPG configs do not re-declare inherited
  `algo_cfg` or `obs_groups`.
- Recipe checkpoint references: fixed pretrained assets may pin a path;
  regularly-retrained artifacts (posttrained teachers/students) use `???` so
  every run states its input explicitly.
- Shared resources (wandb registries/artifacts, datasets) live in the nvidia
  org — never personal or team-restricted orgs other dex members cannot read.
- `dex_rl_*_cfg.yaml` agent configs follow dex-rl's block-preset system; config
  format, `_include` resolution, and loading rules are defined in dex-rl's
  `AGENTS.md`. Keep `obs_groups` (the agent's named observation groups) and `obs_specs`
  (policy architecture); both bind to the task's declared layouts.
- Training agent configs explicitly declare `buffer` with `capacity_slots` and
  `batch_slots` referencing `${num_envs}`, `learner_read: zero_copy`, and
  `window_mode: default`. `num_envs` is per process. `batch_slots` counts acquired
  environment horizons; PPO's `algo_cfg.minibatch_size` counts samples per gradient step.
  See [buffer and batch sizes](docs/manual/reference-training.md#buffer-and-ppo-batch-sizes).

### Compatibility surfaces

Deployment derives its configuration from the trained program run's artifacts,
with hard errors for missing required values. Changes to these compatibility
surfaces must state how existing program runs remain deployable or why they do not:

- `env_hydra_args.txt`, `deployment_manifest.yaml`, `deployment_plan.json`,
  `*_meta.pkl` (`CheckpointMetadata`), resolved `dex_rl_exp.yaml` / agent/env YAMLs and
  checkpoint `asset_pins`/`asset_lineage`;
- deployment plan schema, digest, ports, observation layout names and channel order;
- SHM binary layout shared with robot-control's `shared_memory.hpp` (including
  the Sharpa tactile extension), pinned by `tests/test_sim_shm.py`.

Preserve `checkpoint_metadata_for_env`, checkpoint/ADR sidecars and Kit-free robot
construction. Avoid unrelated deployment edits; validate changes with the sim plant.
Cost changes per tick and justify any budget increase.

## Dependencies

Dextrah builds on the `deps.toml` repos (cloned beside this checkout) — `dex-rl` (its `src/neural_blocks` is the block-graph framework) and
`fabrics-sim` — each with its own root `AGENTS.md`. When a change touches their APIs or
config formats, read that repo's `AGENTS.md` first.
