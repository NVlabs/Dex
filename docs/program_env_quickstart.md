# Program env quick start — Rizon-Sharpa lift as the running example

Paths are relative to the dex checkout; code is named by module and symbol.
The program environment is the repository's only environment stack.

## 0. The shape of the stack

| Layer | Where | What it is |
|---|---|---|
| Robot | `src/dextrah/robots/<robot>/` + `src/dextrah/assets/<robot>/` | plain modules: joint constants, a `RobotProfileCfg`, a `RobotCellCfg` (hands, base, cameras, table world) in the robots index, observation layouts |
| Task | `src/dextrah/envs/<robot>/<task>/` | a `ProgramEnvCfg` subclass, its gym registration, its agent yamls |
| Program | `src/dextrah/tasks/<program>.py` (`lift.py`, `insertion.py` …) built from the shared parts beside it (`robot_rig.py`, `success_chain.py` …) | the tensor program the task builds: scene, sensing, fabric action, success, rewards, vision, deploy plan |
| Agent | `src/dextrah/envs/<robot>/<task>/agents/dex_rl_*.yaml` + `configs/train/<task>/*.yaml` | dex-rl network and algorithm; the recipe names task, algorithm and run |
| Train | `python -m dextrah.training.launch …` → `scripts/rl/train.py` | local, multi-GPU or OSMO; writes the deployment plan at start |
| Deploy | `python -m dextrah.deployment.launch --config configs/deploy/<yaml>` | one process, shared memory + ZMQ, no ROS2; rebuilds the same program on the robot |

Program tasks train and play on dex-rl, through `scripts/rl/train.py` and `scripts/rl/play.py`
([README.md, Training](../README.md#training); `AGENTS.md`, [Training](../AGENTS.md#training-training) and
[Env-program stack](../AGENTS.md#env-program-stack-tensorsprogram)).

## 1. Set up a robot

One index names every robot: `ROBOT_CELLS` in `src/dextrah/robots/__init__.py` maps a profile name to its cell's module and
constant, and `robot_cell(name)` imports it. A task imports its robot's modules directly; deployment and `create_action_layout`
(the pose_pca limits) reach the cell through the index by profile name. The SHM header's robot type is keyed by the same
profile name in its own table, `_ROBOT_TYPE_BY_PROFILE` (`src/dextrah/deployment/sim_shm.py`), and
`tests/test_sim_shm.py::test_robot_types_name_indexed_robots` pins its keys to the index. Rizon-Sharpa is the model to copy:

| File | Holds |
|---|---|
| `src/dextrah/robots/rizon_sharpa/constants.py` | joint names (7 arm + 22 hand), open/closed hand poses, `HOME_POSITION`, hand PCA basis, palm pose limits, FK and collision body names; profile USD/URDF assets resolve through fabrics-sim |
| `src/dextrah/robots/rizon_sharpa/profile.py` | `RIZON_SHARPA_PROFILE_CFG = RobotProfileCfg(name="rizon4s_sharpa", …, action_mode="pose_pca")`; `name` must equal fabrics-sim's robot yaml name |
| `src/dextrah/assets/rizon_sharpa/rizon_sharpa.py` | `RIZON4S_SHARPA_CFG = ArticulationCfg(…)`, USD from fabrics-sim, armature and friction tables; imports via `dextrah.compat.isaaclab_cfg` so it loads without Kit |
| `src/dextrah/robots/rizon_sharpa/cell.py` | `RIZON_SHARPA_CELL = RobotCellCfg(…)`: profile, articulation, a fixed base, one `HandRigCfg` for arm `primary` (palm body, idle hand pose, PCA basis and limits, `ContactRigCfg`, `TactileRigCfg` for the Sharpa TacMap: elastomer bodies, finger and anchor order, blur and the stated ray-cast sensor model), cameras `left`/`center` fixed and `wrist` mounted, its table world (fabric world yaml, table USD, robot shader subpaths, table shader subpath) |
| `src/dextrah/robots/rizon_sharpa/camera_calibration.py`, `camera_intrinsics.py` | measured camera poses and K matrices the cell uses |
| `src/dextrah/envs/<robot>/cspace_reposing/obs_layouts.py` | Plain reposing teacher tables for Kuka-Allegro and Rizon-Sharpa, with named channels and structural contracts. Kuka-Allegro's action width is supplied at build. Other task tables live beside their cfgs too: `src/dextrah/envs/rizon_sharpa/lift/obs_layouts.py` holds `RS_LIFT_TEACHER` (policy 168 / critic 250) and `rs_lift_student(streams)` deriving each camera rig's student table (the students' state 155); `envs/rizon_sharpa/insertion/` (the FMB tables its tasks share), `insertion/fmb/` hold the insertion and FMB tables |

The cell dataclasses (`src/dextrah/robots/cell.py`); every field defaults to `MISSING`, and `tests/program/test_cells.py`
checks that no indexed cell leaves one unset (construction checks only that `hands` is keyed by the profile's arms):

```python
@configclass
class HandPcaCfg:
    eigenvectors: list[list[float]]
    offset: list[tuple[int, float]]
    limits: tuple[list[float], list[float]]  # (mins, maxs) of the pose_pca hand action

@configclass
class HandRigCfg:
    palm_body: str
    idle_q: tuple[float, ...]
    pca: HandPcaCfg | None
    contacts: ContactRigCfg | None
    tactile: TactileRigCfg | None
    fk_point_offsets: tuple[FkPointOffsetCfg, ...]  # () when the FK points are the body origins

@configclass
class TableWorldCfg:
    world_yaml_name: str
    table_usd: str
    robot_shader_subpaths: tuple[str, ...]
    table_shader_subpath: str  # the table's shader under the env prim

@configclass
class RobotCellCfg:
    profile_cfg: RobotProfileCfg
    robot_cfg: ArticulationCfg
    base: FixedBaseCfg | FloatingBaseCfg
    hands: dict[str, HandRigCfg]  # one per arm, keyed by ArmConfig.name
    cameras: dict[str, FixedCameraCfg | MountedCameraCfg]
    world: TableWorldCfg | None
```

A family finds its cell from the task's profile, `robot_cell(profile_cfg.name)`, drives the profile's one active
arm and its hand (`active_arm(profile_cfg)` and `active_hand(profile_cfg)`, its arm's reads named through
`contract.arm_port`; a cspace action chain refuses a robot whose joints are not exactly that arm and its hand,
while pose_pca builds on the active arm of any profile; the fabric adapter still takes one target per fabric arm
part, so a two-arm fabric is not driven), and builds on
`table_world(cell)`, which refuses a cell with no world; a floating base builds like a fixed one (the root spawns at
the profile pose and nothing drives it). `create_action_layout` reads the pose_pca limits from the same index, so the hand's PCA basis, offset
and limits have one source. The base pose stays the profile's
`robot_base_pos`/`robot_base_rot`; `FixedBaseCfg` names only the kind. A part the robot lacks (PCA basis, contacts,
tactile, cameras or world) is `None` with its reason. A cell does not carry the OOB box, image flips or render size (the `src/dextrah/robots/cell.py` module docstring);
those belong to the task family.

The new robot checklist is in [Add a robot](manual/tutorial-robot.md#checklist).

## 2. Set up a task

The Rizon-Sharpa lift lives in `src/dextrah/envs/rizon_sharpa/lift/`:

- `src/dextrah/envs/rizon_sharpa/lift/gym_setup.py` declares four ids in its `TASKS` (`TaskEntry(id, cfg class, agent yaml)`, `src/dextrah/envs/registration.py`) and registers them with `register_program_tasks(TASKS)`, each building `DexProgramEnv`: `Dextrah-RizonSharpa-Lift-Program` (teacher,
  `dex_rl_ppo_cfg.yaml`), `-Lift-Distill-Program` (stereo student, `dex_rl_dagger_cfg.yaml`),
  `-Lift-Distill-LeftWrist-Program` (left + wrist student, `dex_rl_dagger_left_wrist_cfg.yaml`) and
  `-Lift-Distill-FisheyeWrist-Program` (Basler fisheye + wrist student, `dex_rl_dagger_fisheye_wrist_cfg.yaml`).
- The module is listed in `PROGRAM_TASK_MODULES` (`src/dextrah/envs/__init__.py`); `list_tasks()` and `register_task(id)` import every listed module, and an id two modules declare is refused.
- `src/dextrah/envs/rizon_sharpa/lift/program_env_cfg.py` — `class DextrahRizonSharpaLiftProgramEnvCfg(ProgramEnvCfg)`. The fields that matter:

```python
sim_dt = 1/120; decimation = 2; episode_length_s = 10.0; scene.num_envs = 4096
profile_cfg = RIZON_SHARPA_CELL.profile_cfg       # the cell's; cannot be overridden from the CLI
robot_cfg = RIZON_SHARPA_CELL.robot_cfg.replace(prim_path=…)
goal = FixedGoalCfg(tolerance=0.1, position=(0.55, 0.0, 0.75))   # recipe key env.goal.tolerance, …
objects = ObjectSetCfg(spawn_per_env=False, dir="visdex_objects", use_mesh=True, scale_min=1.0, scale_max=1.0)
spawn = SpawnCenterCfg(…); table = TableCfg(max_trans=0.05, max_z_rotation=5°); joint_reset = JointResetCfg(None, None)
finger_curl_gate = FingerCurlGateCfg(min_dist=0.10)
num_adr_increments = 50; success_for_adr = 0.4
min_steps_for_dr_change = 3000                    # ADR patience: five 10 s episodes of env steps
physics_adr_initial_ranges = physics_dr_initial_ranges(RS_PHYSICS_DR)   # where the DR windows start
physics_adr_ranges, adr_custom_cfg_dict, static_params_dict (reward weights)
cameras = {}                                       # teacher is blind

def physics_dr(self): return RS_PHYSICS_DR    # DR declared as data, turned into reset events by assemble_runtime_cfg
def obs_layouts(self): return RS_LIFT_TEACHER          # ordered channels of each network role
PROGRAM = "lift"                                    # the registered builder, build_lift_program
def program_inputs(self):                         # its arguments besides the env; it finds the cell by profile name
    return {"obs": self.obs_layouts(), "finger_curl_gate_min_dist": self.finger_curl_gate.min_dist}
```

  The students subclass it (`DextrahRizonSharpaLiftDistillProgramEnvCfg`, stereo with `RS_LEFT_CAMERA` / `RS_RIGHT_ON_LEFT_CAMERA`, `render_interval=2`,
  `finger_curl_gate = FingerCurlGateCfg(min_dist=None)` — the finger-curl penalty always on;
  `DextrahRizonSharpaLiftDistillLeftWristProgramEnvCfg`, left+wrist, 16:10 wrist render enforced;
  `DextrahRizonSharpaLiftDistillFisheyeWristProgramEnvCfg`, the Basler fisheye + wrist pair, its unrendered RealSense mounts
  kept as Fabric obstacles by `fabric_camera_mounts`) and call `build_lift_distill_program`, which accepts only a camera set `contract.LIFT_DISTILL_RIGS` declares (its
  graph name; ports and the layout table, `rs_lift_student`, follow from the same set). Every camera stream (and a tactile
  task's `TactileCfg`) states its observation delay ranges — whole steps, a sub-step fraction, the pair skew or per-finger
  fraction — zero in every registered task; a nonzero range adds a training-side frame ring (`src/dextrah/nodes/delay.py`).
- The program `src/dextrah/tasks/lift.py` wires its scene and the shared parts in order: `Curriculum` → `LiftScene` (the shared `RobotRig`, then the object and table) → `RobotSensing` →
  `WrenchNode` → `ActionFabric` → `SuccessChain` → four rewards summed by `reward_agg`, then `true_objective` (`LiftTask.__init__`). Roles
  `policy`/`critic` come from the `ObsLayout`; the teacher declares `deployment_plan = NO_DEPLOY`; `DistillLiftTask` adds `Vision`, the
  `teacher` role and `standard_robot_plan`. Graph names must exist in `PROGRAM_NODES` (`src/dextrah/program/contract.py`).
- `DexProgramEnv.__init__` (`src/dextrah/envs/dex_program_env.py`) is the env driver: loads the URDF, sets the action space from the layout, calls
  `cfg.build_program(self)` before Isaac Lab init, runs one dry cycle, derives the observation space.

Checkpoint compatibility uses the completed observation structure, not the table's display
name. Each sidecar's `obs_contract` catalog records exposed tensor keys, ordered parts,
event shapes, dtypes and coordinate data referenced by `ObsPart.basis` and resolved from
the environment cfg and robot profile by `observation_coordinate`.
The dry cycle supplies actual tensor shapes; action widths come from the built action layout.
Changing a table label is harmless. Changing a channel's fixed meaning (units, frame or
encoding) requires a new channel name. Configurable joint, action and sensor coordinates
are referenced by each part's `basis` keys. Missing and name-only stamps are refused: old checkpoints
need their recorded source revision or retraining.

Coordinates identify ordered joints and bodies, action spans and driven links, PCA
eigenvectors, camera keys and pixel flips. Home positions, FK offsets and their frames,
pose reference frames, PCA mean offsets, depth clip ranges, asset-derived torque order,
action limits and camera calibration are outside this record. A matching layout does not
establish equivalent control mappings or algorithm packing/remapping.

A load must match every consumed role within one catalog record; it cannot combine a policy
match from one record with a critic match from another. A catalog may describe several
layouts as a run gains tasks or embodiments. It does not create model input paths, resize
buffers, select weights, or change task-slot bindings; the training host owns that admission.
The pickle sidecar format and separate deployment-plan checks remain in place.

Native warm starts compare the named tensors selected by the loaded components' observation
groups; unused named channels do not constrain them. Packed inputs remain indivisible.
A resume compares all built roles. Both deployment drivers check the inputs their existing
routing serves before loading the policy, and a live swap compares all roles before commit.
Teacher loads compare the student's teacher input with the donor's recorded policy role,
including supplemental consumed inputs, without reconstructing the donor's experiment config.

An external training host using `stage_source.env_cfg_finalizer` must also call
`training.dex_rl_artifacts.check_built_checkpoint_contracts` after `gym.make` and before
model construction or checkpoint restoration, supplying its consumed components and groups.
The finalizer only validates metadata before construction. It cannot establish compatibility
with tensors that do not exist yet; external host integration must provide that final check.

**New task checklist**
1. `src/dextrah/envs/<robot>/<family>/[<flavour>/]{__init__.py, gym_setup.py, program_env_cfg.py, spec.py, obs_layouts.py,
   agents/__init__.py, agents/dex_rl_*_cfg.yaml}` (AGENTS.md, Defining a task).
2. The `gym_setup.py` declares `TASKS` and calls `register_program_tasks(TASKS)`; its module is listed in `PROGRAM_TASK_MODULES`, and its
   `agents` package in `pyproject.toml` package-data. Convention: the id ends in `-Program`.
3. A `ProgramEnvCfg` subclass setting every `MISSING` field (the ADR patience `min_steps_for_dr_change` and the
   physics-DR `physics_adr_initial_ranges` among them), with `physics_dr()`, `PROGRAM` and `program_inputs()`;
   `profile_cfg` and `robot_cfg` derive from the robot's cell.
4. Reuse a program builder, or write a new program from the shared parts and add its graph name to `PROGRAM_NODES`.
5. The task class declares `deployment_plan` or `NO_DEPLOY`; neither is refused by `deploy.declared_plan`.
6. A recipe under `configs/train/` (next section).

Strictness to expect: `ProgramEnvCfg.__setattr__` refuses undeclared fields, so `env.<typo>=…` fails at launch
(`src/dextrah/envs/program_env_cfg.py`), and the hand's idle pose and PCA basis are no cfg fields: the builder reads them from
the robots index. Field comments describe units, frames and consumers. Task geometry and immutable choices live in the
family's `spec.py`; robot and camera facts come from the cell. The design record retains historical decisions and compatibility
breaks, while Git history retains earlier source versions.

## 3. Agent config

Two files per task: the agent yaml (the network and algorithm, lives with the task) and the recipe (what to run, lives under
`configs/train/`). A recipe may move an agent-yaml value but never restate one (`AGENTS.md`, Config & recipe hygiene).

Teacher recipe, `configs/train/lift/rizon_sharpa_lift_teacher.yaml` (its keys; the header comment is omitted):

```yaml
algorithm: ppo
task: Dextrah-RizonSharpa-Lift-Program
config_path: src/dextrah/envs/rizon_sharpa/lift/agents/dex_rl_ppo_cfg.yaml
num_envs: 4096
seed: -1
wandb_project: ???          # filled at launch or training aborts
experiment_name: rs_lift_program_teacher
hydra_args: {}
```

The student recipe `rizon_sharpa_lift_distill_stereo.yaml` adds `algorithm: dagger`, `num_envs: 192`,
`teacher_ckpt: ???`, an `assets:` block pinning the distillation trees, and `hydra_args` (`rollout_horizon: 1`, one epoch, minibatch 192).
The student task cfgs truncate an episode at success themselves (`truncate_episodes_on_success = True`), so no recipe states it.

Agent yaml `src/dextrah/envs/rizon_sharpa/lift/agents/dex_rl_ppo_cfg.yaml`: `rollout_horizon: 24`; it spells
`obs_groups` `obs`/`states`, the `policy.obs_specs` keys, the policy state concat and the normalizer's `ignore_keys` (`[object_goal]`).
The agent owns normalization; dex-rl fills the `???` shapes from the built env and checks no channel order.
Concat → LSTM 1024 → MLP [512, 512] → gaussian + value heads; `algo_cfg` with 30000 updates, lr 1e-4,
minibatch 24576; critic LSTM 2048. The student yaml `dex_rl_dagger_cfg.yaml` sets `requires_cameras: true`, one ResNet image encoder
shared by both eyes with a multiview fusion, DAgger knobs (`bc_weight`, `bc_loss_type: smooth_l1`, aux `pred_object_pos`), roles
`obs`/`states`/`teacher`, and image augmentation; the left + wrist yaml `dex_rl_dagger_left_wrist_cfg.yaml` gives each camera its own
encoder, so the 160x100 wrist trains at its native size beside the 160x120 left eye.

**For a new task** set, in the recipe: `algorithm`, `task`, `config_path`, `num_envs`, `wandb_project: ???`,
`experiment_name` (students also `teacher_ckpt: ???` and the distillation `assets:`). In the agent yaml, spell `obs_groups`,
policy `obs_specs` keys with `???` shapes, state concat inputs and algorithm normalization settings.
Dex-rl only sizes the named channels from the built env and never compares their order with the task's table, so each
recipe stage takes a pin in `tests/program/test_recipes.py` (`KA_PINS`/`RS_PINS`/`DROID_PINS`) that holds its groups and spec keys to the
table.
Hygiene rules: `AGENTS.md`, Config & recipe hygiene. `tests/program/test_recipes.py`
and `tests/program/test_rs_lift_students.py` check the program recipes and student contracts.

## 4. Train

Smoke (2 updates, 48 envs, W&B off):

```bash
python -m dextrah.training.launch --smoke --num_gpus 1 \
  --recipe_yaml configs/train/lift/rizon_sharpa_lift_teacher.yaml
```

Local teacher run, then the stereo student from its checkpoint:

```bash
python -m dextrah.training.launch --local --num_gpus 1 \
  --recipe_yaml configs/train/lift/rizon_sharpa_lift_teacher.yaml \
  -- --wandb_project=<project>

python -m dextrah.training.launch --local --num_gpus 1 \
  --recipe_yaml configs/train/lift/rizon_sharpa_lift_distill_stereo.yaml \
  -- --wandb_project=<project> --teacher_ckpt=<path | wandb:<entity>/<project>/<run>>
```

- The launcher renders `scripts/rl/train.py --algorithm=… --task=… --config_path=… --num_envs=…`; `--dry-run` prints it.
  More than one GPU uses `torch.distributed.run` with `--multi_gpu`; `num_envs` is per process.
- Headless by default; `--viz kit` opens the GUI. W&B on by default, logging to your default entity unless `--wandb_entity` names one; `--no-wandb` turns it off.
- Resume: `--resume=<ckpt | wandb:…>` (`--allow_missing_adr_state` for an old sidecar). Overrides: `algo_cfg.*`, `critic.*`, `env.*`.
- Artifacts: `logs/dex_rl/<exp>_<ts>/` holds the `configs/` snapshots (`dex_rl_exp.yaml`, `agent_cfg.yaml`, `env_cfg.yaml`),
  `env_hydra_args.txt`, `deployment_manifest.yaml` and, for a task with a plan, `deployment_plan.json`, written at training start
  (`_make_save_deployment_artifacts` in `scripts/rl/train.py`). Checkpoints and their `*_meta.pkl` ADR sidecars are saved
  under `nn/` during training (`_make_checkpoint_attachment_writer`, same file). There is no export step later.

Cluster (OSMO):

```bash
python -m dextrah.training.launch --profile configs/local/osmo.toml --pool <pool> \
  --num_gpus 4 --memory 480Gi --workflow_name rs_lift_teacher --seeds 3 \
  --recipe_yaml configs/train/lift/rizon_sharpa_lift_teacher.yaml \
  -- --wandb_project=<project>
```

GPU count and memory per recipe: [README.md, Release recipes](../README.md#release-recipes). The
recipe ships from your checkout; the code is your pushed HEAD, cloned into the public image when the
job starts.

Play a checkpoint:

```bash
python scripts/rl/play.py --wandb_run "name:<entity>/<project>/<run>" --num_envs 4 --num_episodes 10 --track in_success_region
python scripts/rl/play.py --task Dextrah-RizonSharpa-Lift-Program --checkpoint logs/dex_rl/<run>/nn/<checkpoint>.pth --num_envs 4 --track in_success_region
```

## 5. Deploy

Entry point: `python -m dextrah.deployment.launch --config <yaml>`. The run must carry
`deployment_plan.json`; `src/dextrah/deployment/DEPLOYMENT.md` documents the plan schema and runtime.

What runs (`processes` in `src/dextrah/deployment/program/launch.py`): `plant: sim`, the one deploy plant, spawns the program sim
worker then the robot process; `viser` optional; the robot process boots the policy. The robot process (`main` in the same module) scaffolds the task without Kit, checks the manifest's
`physics_dt`/`env_decimation` against it, binds feeds, builds `ProgramRobotHost`, opens shared memory, waits for the first state,
then runs `robot_loop.run`.

Normal camera and tactile delivery must stay within 0.2 seconds; startup/reset waits have a separate limit.
The program worker publishes one physical step per SHM sequence increment; policy cadence comes from the recorded decimation.

The host (`ProgramRobotHost` in `src/dextrah/deployment/program/host.py`) sets `env.cfg.deploy_build` and rebuilds the task's own program with `env.cfg.build_program(env)`, so training and
deployment share one program; it verifies the plan digest, requires a `policy` group whose every channel is a robot-side member or a
declared input, checks every output's shape and dtype, and on CUDA records each mode's tick once with dex-tensors `capture_tick(…).replay`
(a failed capture raises; no eager fallback). Rewards and dones never run. Transport is one process: joints and commands through
`ShmClient` (the yaml's `robot_shm` region), cameras from the sim worker's SHM regions or over the two-part ZMQ wire
(`src/dextrah/deployment/camera_feeds.py`: the declared stereo pair as one `PairedCameraFeed`, every other camera its
own feed, each checked against its recorded image size), TacMap as one more `ZmqFeed` on that wire (5584; unblurred maps in the driver's finger order, matched by name), checked against
the plan's `tactile_record`; one position/velocity target per tick
goes back into shared memory.

The RS lift plan is `standard_robot_plan` (`src/dextrah/tasks/deploy_plan.py`): a `policy` process, a `fabric`
process with a policy/cortex mux, and the sim complement. The robot process boots the policy, which drives from the
first tick. Only the students deploy; the teacher is `NO_DEPLOY`.

Deploy yaml. Allowed keys: `wandb, plant, device, robot_shm, bind_address, cameras, cache_root, tactile, cell, viser`
(`src/dextrah/deployment/DEPLOYMENT.md`). Refused by name: `adr_custom_cfg_dict`, `node_config_overrides`, `sim`,
`cameras.input_resolution` (the sim plant takes `--lockstep off`, the default, or `step`). The checkpoint is never named: it is
derived from `wandb.run` (or `cache_root` + run dir), choosing `latest_*`, else the newest `last_*_ep_N`, else a single non-ADR `best_*`.
The task comes from the run. `cell: rizon4s_sharpa` (the profile name) is required whenever ZMQ cameras or viser are used.

The Rizon-Sharpa program deploy yaml is `configs/deploy/program_rs_sim.yaml`; it states the sim plant's machine facts,
with commented `tactile:` and `viser:` blocks.

Steps:
1. Train the student (section 4). Its run folder already carries the plan, manifest, env args, sidecar and `configs/dex_rl_exp.yaml`;
   a program run missing any of them is refused (`program_run` in `src/dextrah/deployment/artifacts.py`).
2. Copy the yaml to `configs/local/` (git ignores it; an edited tracked yaml makes later cluster submissions refuse), e.g.
   `configs/local/deploy.yaml`, and set `wandb.entity` and `wandb.run` in the copy (the template ships `???` for both, which resolution refuses); uncomment
   its `tactile:` block if the plan streams TacMap.
3. Dry run: `python -m dextrah.deployment.launch --config configs/local/deploy.yaml --print-plan --seed 42` prints every child command; all
   refusals and the cell/camera checks run before any spawn. It writes nothing.
4. Sim in the loop, no hardware:
   ```bash
   python -m dextrah.deployment.launch --config configs/local/deploy.yaml [--mock] [--seed N] [--num_ticks N] [--num_episodes N]
   ```
   Success prints `PROGRAM_SIM_READY`, `PROGRAM_ROBOT_COUNTS`, `PROGRAM_ROBOT_FEEDS`, `PROGRAM_LAUNCH_EXITS`. Related smoke:
   `python -m tests.program_shm_smoke --head all --ticks 200 --device cuda:0 --lockstep off` (`--lockstep step` for the other plant
   mode); GPU tests `tests/program/test_program_launch.py`
   cover the RS stereo and left-wrist students under `--mock`.
5. Offline machine: copy the run's `wandb_downloads/` cache over, then `cache_root:` in the yaml.
6. Stop: Ctrl-C on the launcher (SIGINT to children, 20 s, then kill); `--num_ticks N` stops by itself; any child exiting ends the launch;
   if commands stop arriving the plant falls back to damping.

## 6. Known gaps

- No program deploy yaml names a trained run: `configs/deploy/program_ka_sim.yaml` omits `wandb.run` and
  `configs/deploy/program_rs_sim.yaml` leaves it `???`. The real-robot deploy path is not part of this tree.
- The program sim worker publishes no camera ZMQ; Viser serves only plans whose cameras are the
  stereo pair, so the left-wrist student cannot use it; only Isaac RTX is supported for the sim worker.
- Do not set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (breaks dex-rl under OSMO). A student is pinned to its
  teacher's ADR level via the `*_meta.pkl` sidecar; a teacher without it cannot be distilled.
