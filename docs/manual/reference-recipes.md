# Recipe reference

One yaml per training configuration under `configs/train/`. A recipe is the literal experiment
definition — to change an experiment, edit the yaml or add a new one. The
launcher renders it into a training command and runs it:

```text
python -m dextrah.training.launch --local --num_gpus N --recipe_yaml <path> [--dry-run] [-- <extra args>]
```

`--recipe_yaml` is the recipe path relative to the repo root, for example
`configs/train/lift/kuka_allegro_lift_teacher.yaml`. Every recipe trains
the program environment through `scripts/rl/train.py`, which wraps dex-rl's training
loop. A recipe lives in `configs/train/<task>/`, the env-task folder of the agent yaml its
`config_path` names (`src/dextrah/envs/<robot>/<task>/…`): `lift/`, `clutter_lift/`,
`insertion/` and `cspace_reposing/`. The env folder decides, not the stem or task id. Recipes are
named `<robot>_<family>_<variant>.yaml`, with a unique stem across all folders. The
[ADEPT](tutorial-adept.md) and [DextrAH-RGB](../../docs/methods/dextrah_rgb.md)
method guides list their maintained recipes and stage chains.
Legacy graph tasks and recipes are removed; their runs require their recorded source revision.
`c756533e4` is the last revision that holds the legacy graph env; a `c756533e4:<path>`
citation names a file there, read with `git show c756533e4:<path>`.
Program overrides use the config's record path directly: for example,
`env.table.max_trans`, `env.objects.dir` and `env.goal_path.anneal`.
Camera overrides likewise use `env.cameras.left.img_width`. Recipes carry dotted
keys in `hydra_args`, not nested YAML blocks, and state only values they change.
An explicit `env.starting_adr_increments` in a DAgger stage also sets where the host
holds its ADR: at that start instead of its teacher's level, so stating the default still
moves the pin.
Old flat keys fail at launch and replay; use the recorded source revision for runs with those keys.

## Recipe inventory

The KA lift recipes train `Dextrah-KukaAllegro-Pose-Lift-Program` (the pose teacher,
`kuka_allegro_lift_teacher.yaml`) and `Dextrah-KukaAllegro-Pose-Lift-Distill-Program`
(the stereo student, `kuka_allegro_lift_distill_stereo.yaml`), registered in
[`gym_setup.py`](../../src/dextrah/envs/kuka_allegro/lift/gym_setup.py); the RS lift
program ids are `Dextrah-RizonSharpa-Lift-Program` (the teacher, trained by
`configs/train/lift/rizon_sharpa_lift_teacher.yaml`),
`Dextrah-RizonSharpa-Lift-Distill-Program` (the stereo student,
`rizon_sharpa_lift_distill_stereo.yaml`) and
`Dextrah-RizonSharpa-Lift-Distill-LeftWrist-Program` (the left eye + wrist camera
student), all registered in
[`gym_setup.py`](../../src/dextrah/envs/rizon_sharpa/lift/gym_setup.py). The Basler
fisheye + wrist camera student `Dextrah-RizonSharpa-Lift-Distill-FisheyeWrist-Program`,
registered in 1.0.0, is not in 1.1.0. Every RS lift
checkpoint's sidecar records a structural observation contract: ordered channels,
shapes, dtypes and coordinate meanings. Layout names are display labels. A sidecar
without a structural contract is refused before the env is built; after construction,
every consumed role must match one catalog record before weights load. A recorded
`env.obs_layout` override fails loud as an unknown key: replay
such a run at its recorded source revision.
The RS clutter lift program ids are registered in
[`gym_setup.py`](../../src/dextrah/envs/rizon_sharpa/clutter_lift/gym_setup.py), their
recipes in `clutter_lift/`:

| Program id | Recipe | Task |
|---|---|---|
| `Dextrah-RizonSharpa-ClutterLift-Program` | `rizon_sharpa_clutter_lift_teacher.yaml` | the state teacher: pick the target out of five objects; trains and plays only |
| `Dextrah-RizonSharpa-FoveatedClutterLift-Program` | `rizon_sharpa_clutter_lift_foveated_ppo.yaml` | the same lift from one gazed foveated image of the centre Basler fisheye, the object named by an instruction |
| `Dextrah-RizonSharpa-FixedCameraClutterLift-Program` | `rizon_sharpa_clutter_lift_fixed_camera_ppo.yaml` | the foveated task without a retina or a gaze, from that camera's whole 480x300 image |
| `Dextrah-RizonSharpa-TactileFoveatedClutterLift-Program` | `rizon_sharpa_clutter_lift_tactile_foveated_ppo.yaml` | the foveated task with the hand's TacMap maps (PhysX only) |
| `Dextrah-RizonSharpa-TactileFixedCameraClutterLift-Program` | `rizon_sharpa_clutter_lift_tactile_fixed_camera_ppo.yaml` | the fixed-camera task with the hand's TacMap maps (PhysX only) |

The camera tasks train from scratch and name no teacher checkpoint. The foveated and
fixed-camera tasks deploy on the sim plant.
[FOVI-Dex](tutorial-fovidex.md) covers the encoders and the access they need, training,
evaluation and deployment.
The clutter lifts retain additive orientation noise; setting their inherited
`env.object_rot_noise_mode` to `so3` is refused during validation or build.

The Droid lift program ids are `Dextrah-Droid-Lift` (the Droid lift teacher,
`droid_lift_teacher.yaml`) and `Dextrah-Droid-Lift-Distill` (its stereo student,
`droid_lift_distill_stereo.yaml`), registered in
[`gym_setup.py`](../../src/dextrah/envs/droid/lift/gym_setup.py). Their grasp shaping, contact
penalty and arm PD gains are the records `env.grasp.*`, `env.contact_penalty.deadband_n` and
`env.arm_gains.{stiffness,damping}`. The contact penalty's peak is the top of its ADR range
`env.adr_custom_cfg_dict.contact_penalty.scale`. Their material ranges stay at (1.0, 1.0), the
friction and restitution the existing Droid checkpoints trained at. Friction DR is a recipe
override of `env.physics_adr_ranges.{robot,object}_physics_material`.
The Droid's layouts remove annealed-zero noisy velocities and fabric velocity/acceleration,
keeping measured finger forces: teacher policy 62 columns, critic 99, stereo student 52 state
columns. Droid checkpoints without the matching structural contract are refused. Retrain the teacher, then its student,
or replay existing checkpoints at their recorded source revision.
All program families (KA/RS lift, the Droid lift, FMB/insertion, and reposing)
sample robot and object materials from the current ADR ranges by default. The task's
`physics_adr_initial_ranges` and `physics_adr_ranges` own those ranges; a teacher-pinned student samples at its pinned level. The task
states its ADR patience `min_steps_for_dr_change`; a run that changes the episode
timing states its own patience too, since nothing re-derives it.
The separate material-window recipe and `env.material_adr` selector are removed.
Recorded runs carrying that selector are refused;
use their recorded source revision for replay or deployment. Historical runs
with fixed materials also need their recorded source to reproduce that distribution.
Post-training insertion recipes are named `<robot>_insertion_<stem>.yaml`.
A chain's BC stage trains a `-BC-Program` task with its reposing teacher's channels
as the `teacher` role; PPO then trains the corresponding `-Program` task.
Every chain launch states its robot's cspace reposing teacher through
`-- --teacher_ckpt=<ref>`, filling `teacher_ckpt: ???`. A distillation student's
teacher is a chain's PPO output, selected the same way.

| Program recipe | Program ids (BC → PPO, or the student) |
|---|---|
| `kuka_allegro_insertion_posttrain_fmb` | `Dextrah-KukaAllegro-Cspace-FMB-BC-Program` → `Dextrah-KukaAllegro-Cspace-FMB-Program` |
| `rizon_sharpa_insertion_posttrain_fmb` | `Dextrah-RizonSharpa-Cspace-FMB-BC-Program` → `Dextrah-RizonSharpa-Cspace-FMB-Program` |
| `rizon_sharpa_insertion_posttrain_bookshelf_shoe` | `Dextrah-RizonSharpa-Cspace-BookshelfShoe-BC-Program` → `Dextrah-RizonSharpa-Cspace-BookshelfShoe-Program` |
| `rizon_sharpa_insertion_posttrain_lw_test_tube` | `Dextrah-RizonSharpa-Cspace-LWTestTube-BC-Program` → `Dextrah-RizonSharpa-Cspace-LWTestTube-Program` |
| `rizon_sharpa_insertion_posttrain_motor_rotor_insertion` | `Dextrah-RizonSharpa-Cspace-MotorRotorInsertion-BC-Program` → `Dextrah-RizonSharpa-Cspace-MotorRotorInsertion-Program` |
| `rizon_sharpa_insertion_posttrain_plug_socket` | `Dextrah-RizonSharpa-Cspace-PlugSocket-BC-Program` → `Dextrah-RizonSharpa-Cspace-PlugSocket-Program` |
| `kuka_allegro_insertion_distill_posttrain_fmb_vision` | `Dextrah-KukaAllegro-Cspace-FMB-Distill-Vision-Program` |
| `rizon_sharpa_insertion_distill_posttrain_fmb_vision` | `Dextrah-RizonSharpa-Cspace-FMB-Distill-Vision-Program` |
| `rizon_sharpa_insertion_distill_posttrain_fmb_visuotactile` | `Dextrah-RizonSharpa-Cspace-FMB-Distill-Visuotactile-Program` |

The reposing teachers `Dextrah-KukaAllegro-Cspace-Reposing-Program` (with its
`-Gravity-Anneal`, `-Contact-Gated` and `-Contact-Gated-Gravity-Anneal` variants) and
`Dextrah-RizonSharpa-Cspace-Reposing-Program` (with `-Gravity-Anneal` and
`-Force-Penalty`) are registered in each robot's `cspace_reposing/gym_setup.py` and pretrain
from `<robot>_reposing_<variant>.yaml`. A program PBT recipe's agent yaml carries a
`pbt:` block spelling `enabled: false` and its identity `???`: the launcher's `--pbt`
fan-out fills both (see [cluster runs](reference-cluster.md)), and `--smoke` runs the block inert. The population
ranks on the `true_objective` episode extra, and every published snapshot and its
best-archive copy carries a `_meta.pkl` sidecar. Only the `-Gravity-Anneal` ids have a
recipe in this release.

| Program recipe | Program id | Agent yaml (`<robot>/cspace_reposing/agents/`) | Policies |
|---|---|---|---|
| `kuka_allegro_reposing_pretrain_pbt` | `Dextrah-KukaAllegro-Cspace-Reposing-Gravity-Anneal-Program` | `dex_rl_reposing_pbt_cfg.yaml` | 8 |
| `rizon_sharpa_reposing_pretrain_pbt` | `Dextrah-RizonSharpa-Cspace-Reposing-Gravity-Anneal-Program` | `dex_rl_reposing_pbt_cfg.yaml` | 16 |

Many of these recipes have a Newton twin, `<PhysX twin stem>_newton.yaml`; the
[Newton twin table](reference-physics.md#newton-twins) lists them with their contact blocks.

Play program checkpoints with `scripts/rl/play.py`.

Use `--dry-run` to print the exact command without running it. `--num_gpus`
is required: the GPU count is launch provisioning, owned by the invoker so
it cannot drift from the job's resource request. Most recipes train on 4 GPUs;
the PhysX reposing PBT populations take 8 per policy, the Newton ones 4.

## Schema

Every recipe runs `scripts/rl/train.py`. `hydra_args` holds the hydra
overrides, `mounts` (optional) lists the cluster data the job needs, `assets`
(optional) pins the store trees the run reads (see [asset trees](reference-assets.md)), `stages`
(optional) makes it a chain (see [stage chains](#stage-chains)), and every other top-level key is
an argparse flag for the entrypoint:

```yaml
assets:                        # tree name: immutable HF root (see [asset trees](reference-assets.md))
  distillation_backgrounds: hf://datasets/nvidia/dex-assets@fd90da618d15ea2616a479e769b6102d497f3ced/textures/distillation_backgrounds
algorithm: dagger              # training flags, in order (--algorithm=dagger, ...)
task: Dextrah-KukaAllegro-Pose-Lift-Distill-Program
config_path: src/dextrah/envs/kuka_allegro/lift/agents/dex_rl_dagger_cfg.yaml
num_envs: 192
wandb_project: ???
teacher_ckpt: ???
hydra_args:                    # flat dotted hydra overrides, in order
  algo_cfg.minibatch_size: 192
  env.objects.dir: visdex_objects
```

Every recipe declares `wandb_project: ???` — **every launch chooses its project**
with a trailing `--wandb_project=<project>`. Recipes hold only per-experiment W&B
data (`wandb_tags`).

Rendering rules (full details in the `src/dextrah/training/launch.py` docstring):

- Flag entries become `--key=value`; `true` emits a bare flag (store_true
  style), `false`/`null` omits it. Flags that take a true/false *value* must
  use the strings `'true'`/`'false'` instead.
- `hydra_args` entries become `key=value` with the key verbatim — `+`/`++`
  prefixes (hydra append/force) and escaped dots are just part of the key.
- Booleans render lowercase, lists compact (`[a,b]`), empty strings as an
  empty right-hand side.
- Mapping-valued flags, nested `hydra_args`, and launcher-owned keys
  (`num_gpu`, `num_gpus`, `multi_gpu`, `recipe_yaml`, `snapshot_yaml`,
  `log_dir_root`) are rejected at load time.
- A value of `???` (OmegaConf's mandatory-value convention) declares a
  **required-at-launch** key. It renders like any other value; a trailing
  override fills it (hydra last-wins), and training aborts on startup
  listing any left unfilled (`src/dextrah/training/required_values.py`).
  Declarations live in the agent yaml that owns the key (the PBT block's
  per-job identity); a `???` recipe value behaves identically (the recipes'
  `wandb_project` and `teacher_ckpt` flags).

## How overrides work

The recipe is always rendered in full; nothing in it is substituted or merged:

- `--num_gpus N` shapes command structure inside the launcher (N>1:
  `torch.distributed.run` + `--multi_gpu`; 1: plain single-process python)
  and never appears as a token itself.
- Everything after `--` is appended verbatim *after* the recipe's tokens and
  wins by coming last: argparse takes the last occurrence of a flag, hydra the
  last occurrence of an override key. Tokens with no recipe counterpart are
  simply additive.

```bash
# Generic smoke: 2 iterations at 48 envs with wandb off — the launcher derives the
# scale overrides from the recipe (every minibatch-like key it declares), so
# a recipe that gains one is still shrunk. Trailing overrides still win, e.g.
# `-- algo_cfg.num_updates=20` for a longer run.
python -m dextrah.training.launch --smoke --num_gpus 1 \
  --recipe_yaml configs/train/lift/kuka_allegro_lift_teacher.yaml

# distillation needs a teacher; everything else is identical
python -m dextrah.training.launch --smoke --num_gpus 1 \
  --recipe_yaml configs/train/lift/kuka_allegro_lift_distill_stereo.yaml \
  -- --teacher_ckpt=wandb:<entity>/<project>/<teacher-run-id>
```

`--smoke` also reads the agent yaml named by
`config_path` (after resolving `_include` presets) and writes its
`minibatch_size` and `batch_size` keys as the smoke env count and its
`policy_update_after` (the PPO critic-only warm-up) as 0, so the actor
updates within the smoke. Recipes may override declared values when the run
changes them; a key present in both the recipe and agent yaml is written
only once. An
agent yaml value spelled `???` declares no type, so a recipe that states it (a PBT
block's `num_policies`; its other `???` keys are the launcher's) may give any type.
Each program recipe stage must declare `config_path` so the launcher can read
its agent yaml without loading the task registry.
Program smoke runs use dex-rl's config loader, so dex-rl (with its `neural_blocks`)
must be available in the launcher environment. If the resolved yaml declares
no minibatch-like keys, it contributes no additional minibatch overrides: omitted
keys keep dex-rl's defaults. Declared keys, whether integer or `null`, receive
the smoke overrides described above. Trailing overrides still win; see
[buffer and minibatch sizing](reference-training.md#buffer-and-ppo-batch-sizes).

Turning wandb off per run: trailing `--no-wandb` (dex-rl's parser is
later-flag-wins). Runs are headless by default (Isaac Lab 3 has no `--headless`
flag); render locally with a trailing `--viz kit`.

## Program config keys

Program env keys name their Python fields directly, including nested records such as
`env.table.max_trans`. Unknown keys are refused at launch and replay; old flat names
are not translated. Program-env runs recorded before the nesting change are not
replayable with new code; use their recorded source revision.

## Distillation teacher selection

The canonical workflow is to train a teacher for your task and intended physics
setup, then explicitly select its checkpoint when launching distillation. The
unified Kuka and Rizon recipes work across physics backends and do not choose a
pretrained teacher run for you.

Fill the recipe's `teacher_ckpt: ???` with a trailing
`--teacher_ckpt=wandb:<entity>/<project>/<teacher-run-id>` or a local checkpoint
path. The recipe intentionally has no default teacher checkpoint.

Pass it after the launcher's `--`. Physics and renderer selectors do not select
a teacher. A student inherits none of its teacher's environment overrides: its
recipe or command line states them itself. Every run writes and uploads its own
merged result.

A student starts at the ADR level recorded in its teacher
checkpoint's `*_meta.pkl` sidecar and stays there (`enable_adr_advancement` off) —
imitation is only in-distribution at the teacher's curriculum position. A teacher
without the sidecar cannot be distilled from; a run that sets `start_at_max_adr` or states
`env.enable_adr_advancement` on a student is an error (`src/dextrah/training/teacher_adr.py`).
A student run that states
`env.starting_adr_increments` (the insertion BC warm-start stages, or a trailing token
after the launcher's `--`) starts there instead, its teacher's sidecar unread, and is
frozen there all the same. Only a run whose algorithm consumes a teacher is
pinned, so a stage chain's PPO stage, handed its BC stage's `--teacher_ckpt` by the
passthrough, keeps its own curriculum.

## Special cases

- **PBT recipes** launch one job per policy and use the top-level `pbt.*` keys
  ([PBT.md](../../src/dextrah/training/pbt/PBT.md)). The launcher supplies the
  required policy index and shared workspace, and a lost worker is resubmitted
  with `--pbt_policy_idx <i>` and its population's dependency commits
  (`--dep_commit`, see PBT.md). Policies rank only on completed-episode
  `true_objective`, not on the optimization reward. The reposing PBT yamls hold
  replacement and mutation behind `pbt.min_best_objective=0.05`, so
  accidental-success noise cannot churn the population before one lineage
  bootstraps. The normal cluster retry budget
  applies to every policy and resets after an accepted exploit starts a new
  lineage; shared crash recovery does not replenish it. PBT requires
  `pbt.num_policies >= 3`: the shared selector needs at least three valid
  objectives before replacement or mutation can run. Smaller populations are
  rejected during submission and runtime configuration validation.
- **Distillation recipes** whose student enables background replacement (all but
  the Droid student) read their background images from the
  `distillation_backgrounds` tree they pin under `assets:`; every one requires a teacher
  (a wandb run or a local checkpoint via trailing override).
- **Allocator**: the launcher sets NO `PYTORCH_CUDA_ALLOC_CONF` default —
  opt-in only, exported by the caller with an explicit reason. The startup
  log line shows the active mode (`torch default` unless opted in). Note
  `expandable_segments:True` is incompatible with dex_rl's cross-process
  CUDA sharing under OSMO seccomp and has broken distillation runs.

## Stage chains

A recipe with `stages:` runs two or more training runs back to back in one
launch — one CLI call, one OSMO task, one pool/GPU/memory request and one mount
set shared by every stage (so a state-only stage and a vision stage cannot share
a chain). Every top-level key other than `mounts`/`stages` is the
job-level body each stage inherits — task, env count, env domain overrides —
stated once; a stage adds keys
or overrides with a different value (restating an inherited value is an error).
Document order is execution order. From the second stage on, `handoff: <flag>`
names the flag the launcher fills with the previous stage's terminal checkpoint,
read from the `final_checkpoint.txt` marker dex-rl writes on normal completion
under the stage's launcher-owned train dir `logs/dex_rl/<recipe stem>/<stage>/`
(the marker verifies completion independently of the process exit code). Each
stage needs an `experiment_name`.

Under OSMO every stage is its own W&B run named `<workflow id>-<stage>`, grouped
by workflow id, so the PPO stage of workflow `X` is `wandb:<entity>/<project>/X-ppo`.
The passthrough after `--` reaches every stage; a stage's handoff flag and `--resume`
are refused there, as is a `resume` key in a chain recipe. `--stage NAME` runs
one stage alone and then expects its input in the passthrough — the handoff
flag, or `--resume` — which is also the re-entry after
a lost task: `--stage ppo -- --init_policy_ckpt=wandb:<entity>/<p>/X-bc --wandb_run_id=X-ppo
--wandb_group=X` before the ppo stage uploaded a checkpoint, or
`--stage ppo -- --resume=wandb:<entity>/<p>/X-ppo --wandb_run_id=X-ppo --wandb_group=X`
after. `--smoke` runs every stage at smoke scale, including the hand-off, and
rewrites a stage's `policy_update_after` to 0 so the policy-update path is
exercised.

## Adding a recipe

Copy the closest existing recipe under `configs/train/` and edit.
`pytest tests/test_training_launch.py` parses and renders every committed
recipe, so schema mistakes fail fast; validate the new one with `--dry-run` and a
`--smoke` run.
