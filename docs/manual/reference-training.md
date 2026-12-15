# Training workflows

Training dex-rl policies on dex tasks with `scripts/rl/train.py`, directly or through the recipe
launcher.

## Launching training

The recipe launcher ([recipe reference](reference-recipes.md)) renders each recipe into
a `train.py` command; `python -m dextrah.training.launch --local --dry-run --num_gpus <N>
--recipe_yaml <recipe>` prints the exact command a recipe runs, with the
`--asset_tree=<tree>=<root>` flags `train.py` requires for each tree the task and agent declare
(the examples below leave them out). Without `--config_path`, `train.py` reads the task's
registered agent yaml.

### Single GPU (PPO teacher)

```bash
python scripts/rl/train.py --algorithm ppo \
    --task Dextrah-KukaAllegro-Pose-Lift-Program \
    --num_envs 4096 --wandb --wandb_project <project> \
    --experiment_name ka_lift_teacher \
    --seed 42
```

### Multi-GPU (PPO teacher)

```bash
python -m torch.distributed.run --standalone --nproc_per_node=2 \
    scripts/rl/train.py --algorithm ppo --multi_gpu \
    --task Dextrah-KukaAllegro-Pose-Lift-Program \
    --num_envs 4096 --wandb --wandb_project <project> \
    --experiment_name ka_lift_teacher \
    --seed 42
```

### Resume after a launcher restart

Every W&B checkpoint upload ends with one more run file, `nn/recovery.json`: a
manifest naming the save's update, run id and seed, with the sha256 of the
checkpoint, its ADR sidecar and the run config. Add `--resume_own_wandb_run` to a
non-PBT training command to resume from it when a fresh launcher starts:

```bash
python scripts/rl/train.py --algorithm ppo \
    --task Dextrah-KukaAllegro-Pose-Lift-Program --num_envs 4096 \
    --wandb --wandb_entity <entity> --wandb_project <project> \
    --wandb_run_id <stable-run-id> --seed 42 --resume_own_wandb_run
```

Use the same project, entity, run identity and seed on restart. Identity is
`--wandb_run_id` when supplied, otherwise `OSMO_WORKFLOW_ID`; the opt-in refuses
to use a generated timestamp identity or disabled/offline W&B. An explicit seed
must equal the one the manifest records (`--seed -1` is unchecked), so distinct
seeds need distinct run identities. Explicit `--resume` takes precedence over
own-run discovery.

A replacement OSMO workflow has a new `OSMO_WORKFLOW_ID`, so it must name the
original run explicitly. Workflow `A` trains under its default identity: run
id and name `A`. Its replacement, workflow `B`, passes the original identity
with the same entity, project and explicit seed:

```bash
python scripts/rl/train.py --algorithm ppo \
    --task Dextrah-KukaAllegro-Pose-Lift-Program --num_envs 4096 \
    --wandb --wandb_entity <entity> --wandb_project <project> \
    --wandb_run_id A --seed 42 --resume_own_wandb_run
```

Without `--wandb_run_id A`, workflow `B` looks up run `B`, finds nothing and
starts fresh at update 0. A named recipe stage runs as `<workflow id>-<stage
name>` (`src/dextrah/training/launch.py`), so its replacement supplies the full
original stage id, for example `--wandb_run_id A-ppo`, never `A`. Nothing
records or forwards the original identity on resubmission: whoever resubmits
the workflow supplies it.

The W&B project must already exist and be readable. A missing or inaccessible
project is an error; a fresh start needs proof: the run does not exist, or it
holds neither a manifest nor any checkpoint. A run with checkpoints but no
manifest (begun before manifests existed) is an error naming them.

Discovery reads the manifest fresh, downloads its files into a private local
cache and checks every digest before the host adopts the recorded
configuration. The existing native resume path then restores learner weights,
optimizer, learning rate, normalizers, update counter and the ADR curriculum
from that checkpoint and its sidecar. Authentication and network errors stop
startup. So does a torn bundle, a file missing or failing its digest, as when the
process died between one save's uploads: nothing older is offered, and a person
resumes by hand with `--resume` (a machine whose cache already verified the bundle
W&B still serves restores it). Keep `save_interval` long enough for one
checkpoint to finish uploading before the next save replaces it: a faster
cadence keeps pairing one save's checkpoint with another's manifest, so a
restart meets a torn bundle.

A restart before the first save starts at update 0. Work since the last
complete save is lost; simulation state is not checkpointed. The manifest adds
one small file per run beside the existing `nn/latest_*` uploads; checkpoint
uploads, deployment sidecars and explicit resume references keep their formats.

`tests/smoke/resume_own_run_restart.py` is the manual end-to-end restart check.
It runs the real launcher at 48 environments against the scratch project
`dex-rl-recovery-smoke` of the W&B entity you pass, waits for a complete save, kills the
training session, restarts it and asserts that the fresh launcher restored that
update and its ADR curriculum. It kills only while the verified save is still
the newest, so a pass does not qualify a preemption during an upload (that
restart meets a torn bundle and stops for a person), nor cluster resubmission
with the original identity. It needs an authenticated W&B, the simulator
environment and an idle GPU, and takes about two minutes. Run it from the
repository root after changes to the resume path, the recovery module or a W&B
SDK bump; `pytest tests/` does not collect it:

```bash
python tests/smoke/resume_own_run_restart.py --wandb_entity ENTITY [--timeout S]
```

### Action chunks

Action chunking supports deferred student observations for synchronous DAgger on
the program environment. The student predicts several controls per decision. The
state teacher runs at its checkpoint's native chunk cadence on fresh state, and
post-control auxiliary targets stay fresh, while
student images and features refresh only at student decisions with the default
zero observation delays. Configuring nonzero camera delays requires capturing
those cameras every control step to populate their history; student features
and inference still run only at decisions. The control-step duration must match
the teacher's training environment.

Horizons and recurrent lengths count control steps and contain complete chunks;
storage and minibatches count decision rows. Single-action auxiliary heads retain `(D,)`;
multi-action heads emit `(K, D)` predictions: offset
s predicts the state at t + s + 1. Geometry labels are read after each control;
resetting and padded labels are excluded by a distinct auxiliary mask. Valid
losses average usable predictions, excluding reset/padded labels from the loss,
denominator and normalization statistics. The same rule applies to single-action
auxiliary recipes; chunk length does not multiply the loss. Multi-action training supports PPO,
synchronous SAPG and synchronous DAgger; SAC/TD3 support single actions only. See dex-rl's
`docs/action_chunking.md` for the storage and loss contracts.

### Buffer and PPO batch sizes

Training agent YAMLs explicitly declare the standalone buffer:

```yaml
buffer:
  capacity_slots: ${num_envs}
  batch_slots: ${num_envs}
  learner_read: zero_copy
  window_mode: default
```

One slot holds one environment's `rollout_horizon` control steps, stored as
`decision_horizon = rollout_horizon / action_chunk_size` policy decisions.
`batch_slots` selects the number of horizons acquired for an update, so the
update contains `batch_slots * decision_horizon` decision rows.
PPO's `algo_cfg.minibatch_size` controls how those rows are divided into gradient
steps; it does not size the buffer. `critic.minibatch_size` separately sizes
critic gradient steps.
Both slot counts reference the runtime environment count instead of repeating
a fixed number. Under standalone `torchrun`, `num_envs` and these slot counts
are per process; the total environment count is `num_envs * WORLD_SIZE`.
PPO and DAgger use `window_mode: default`.

An explicit `null` actor or critic `minibatch_size` is resolved by dex-rl when the
algorithm binds its buffer, from `batch_slots * decision_horizon / num_epochs`
per learner rank. Recurrent minibatches must contain whole decision sequences
(`algo_cfg.seq_length / action_chunk_size` rows); feed-forward minibatches use
individual rows. Epoch counts stay authored: a count that does not divide the
available rows or sequences raises an error. Explicit integer sizes are preserved.
An omitted key keeps that algorithm's fixed dataclass default, independent of
`num_envs`; it does not request automatic sizing. Single-action policies retain
their full control-step batch because every control step is a decision.

The declared `buffer` block also enables `buffer.*` overrides in launch commands
and recipes. Under dex-scale, `PerNode` sets the shared pool capacity, learner
batch size and read mode; the resolved agent YAML supplies `window_mode`.

### Vision DAgger student

The KA lift stereo student with its recipe's settings
(`configs/train/lift/kuka_allegro_lift_distill_stereo.yaml`): one-step rollouts, one
epoch, the whole 192-env batch per minibatch. Its asset trees are the recipe's `assets:`
([asset trees](reference-assets.md)).

```bash
python -m torch.distributed.run --standalone --nproc_per_node=4 \
    scripts/rl/train.py --algorithm dagger --multi_gpu \
    --task Dextrah-KukaAllegro-Pose-Lift-Distill-Program \
    --teacher_ckpt wandb:<entity>/<project>/<TEACHER_RUN_ID> \
    --num_envs 192 --wandb --wandb_project <project> \
    --experiment_name ka_lift_program_distill_stereo \
    rollout_horizon=1 \
    algo_cfg.seq_length=1 \
    algo_cfg.num_epochs=1 \
    algo_cfg.minibatch_size=192
```

### Image streams of different sizes

The Rizon-Sharpa left + wrist student (`Dextrah-RizonSharpa-Lift-Distill-LeftWrist-Program`)
encodes each camera with its own single-view `ImageEncoderBlock` (one node per
stream, own weights and BatchNorm), so its two views train at their native
sizes — no letterbox canvas. The fusion takes one token sequence per view
(`inputs: [left_tokens, wrist_tokens]`).

Equal-size streams (the stereo students) share one encoder through a single two-view
node: one backbone call over the concatenated views, which requires one image size.
Mixing them up fails at policy construction: a shared node with
unequal sizes raises naming both shapes.

### Periodic in-distribution evaluation

Periodic evaluation is opt-in and configured in multiples of the live
environment episode length:

```yaml
evaluation:
  enabled: true
  frequency_episodes: 2.0
  duration_episodes: 1.0
  early_episodes: []
  video:
    enabled: true
    type: viewport
    num_timesteps_to_record: -1
    upload_to_wandb: true
    viewport:
      resolution: [1280, 720]
      origin_type: env
      env_index: 0
      eye: null
      lookat: null
```

At each configured boundary, training pauses while the same policy runtime and
environment runner as standalone play execute a deterministic frozen-policy
evaluation. The collector and learner are bypassed. Results are logged under
`Eval/`; for example, training's `Info/in_success_region` is paired with
`Eval/Info/in_success_region`.

Evaluation videos have no separate cadence. `type: viewport`
records one plain simulator viewport as `Video/viewport`, and also works for state-only policies by enabling offscreen rendering before Isaac
Sim starts. Viewport resolution, origin, environment index, and pose inherit
from `env_cfg.viewer` unless explicitly overridden.

For a program vision policy, select `evaluation.video.type=observations` to
record its named camera inputs without a viewport. For example:

```yaml
video:
  enabled: true
  type: observations
  num_timesteps_to_record: -1
  upload_to_wandb: true
  observations:
    image_keys: [img_left, img_wrist]
    num_envs_to_record: 3
    render_every_step: false
    reward_component_keys: []
```

This `video` block lives under `evaluation` above. Omit `image_keys` to select
all declared policy/auxiliary image channels in the first available modality
from `modality_priority` (RGB by default; the recognized modalities are `rgb`,
`depth`, `albedo` and `mask`, and an unknown one fails naming it). Explicit keys
must be declared outputs. Selected policy/auxiliary aliases may share a graph
output; the same selected name pointing to different outputs is an error. A
packed policy has no named channels: use `evaluation.video.type=viewport`.

RGB policy tensors are CHW floats in [0, 1]; raw uint8 inputs are HWC. Masks use
a fixed [0, 1] grayscale range. A depth channel uses a fixed grayscale range from
zero to its camera stream's `depth_clip_far` metres (`env.cfg.cameras`), labeled
on each panel; a depth channel no camera stream renders fails at construction.
Scaling applies only to the recorder's CPU images; policy inputs remain in metres.

Each of the first `num_envs_to_record` environments (at most `num_envs`) gets a
labeled panel containing every selected camera at its native size. Panels are
padded, never resized, and stream to
`videos/observations/latest/obs_env_<index>.mp4` at the control-step cadence,
uploaded as `Video/obs_env_<index>`. `render_every_step=false` reads held buffers
without advancing camera or policy computation. With `true`, dex-rl requests
camera refresh during the recorded evaluation window and the recorder resolves
only the selected image outputs. Policy inference cadence is unchanged.

Optional `reward_component_keys` name extras the task's `get_rewards` declares,
each a scalar (one trace shared by every panel) or a per-environment tensor; an
undeclared key or another shape fails at construction, and a non-finite value
fails the segment. Image channels and reward components are resolved again at
each segment, so a program hot swap is checked against its own outputs. Only
scalar trace history is kept for the segment; images stream to the encoder.
Recorded evaluations add CPU encoding and device-to-host copies; training with
video disabled does no recording work. `observations.recorder_type` must remain
unset.

These first-pass evaluations reuse the training environment distribution, then
reset collector state before training resumes. Held-out objects, textures, and
physics settings are future extensions. Because the environment instance is
shared, evaluation also consumes its random-number stream and can advance
environment-owned ADR state.

### Smoke test (small, 2 GPUs, local teacher)

The launcher's `--smoke` validates the full DAgger pipeline (teacher load, student build,
vision encoder, collector, BC update) in 2 updates at 48 envs per process with W&B off,
shrinking the recipe's minibatch keys to match. A local teacher checkpoint skips W&B entirely.

```bash
python -m dextrah.training.launch --smoke --num_gpus 2 \
    --recipe_yaml configs/train/lift/kuka_allegro_lift_distill_stereo.yaml \
    -- --teacher_ckpt=logs/dex_rl/<teacher-run>/nn/<checkpoint>.pth
```

### Saved artifacts

Each training run saves to `logs/dex_rl/<experiment_name>_<timestamp>/` (a stage
of a launcher `stages:` chain under `logs/dex_rl/<recipe stem>/<stage>/`):

- `nn/best_*.pth` — best checkpoints, written when the agent yaml sets `save_best`: by its
  `best_selector`, which in the release teachers and FMB students keeps one per ADR level
  (`best_adr<level>_*`, by smoothed `Info/in_success_region` within the level); without a
  selector, one by mean reward
- `nn/last_*.pth` — periodic checkpoint (`save_interval` updates), uploaded to W&B as
  `nn/latest_*.pth`
- `configs/dex_rl_exp.yaml` — full experiment config (auto-loaded by play/deploy)
- `configs/agent_cfg.yaml` — resolved agent config, also stored under W&B `agent`
- `configs/env_cfg.yaml` — finalized environment config, also stored under W&B `env`
- `deployment_plan.json` — the deployment plan the robot host rebuilds the run from
- `env_hydra_args.txt` — env hydra overrides used during training

All artifacts are uploaded to wandb unless `--no-wandb` is passed (W&B is on by default).

The saved dex-rl experiment and agent configs include output-only runtime metadata:

```yaml
runtime:
  world_size: 4
  num_envs_per_process: 4096
  total_num_envs: 16384
```

These values describe the active training processes. The configured `num_envs`
remains per process; loading an earlier snapshot does not reuse its runtime
metadata. Dex-rl's shared logger helper derives fresh values for each run;
`agent_cfg.yaml` records the same runtime values as W&B's `agent.runtime` section.

### Common overrides

Hydra-style `prefix.key=value` tokens, dispatched per top-level dex-rl
YAML namespace:

- `algo_cfg.<key>=<val>` — PPO / DAgger hyperparameters (`minibatch_size`,
  `num_epochs`, `seq_length`, `num_updates`, `optimizer.lr`, …); dex-rl refuses a key the
  algorithm does not read.
- `policy.<key>=<val>` — fields of the policy's block graph (e.g.
  `policy.graph.encoder.lstm_units=2048` on the KA lift teacher); a path the yaml does not spell
  is created with only a printed notice, so match the yaml's spelling.
- `critic.<key>=<val>` — critic training params
  (`minibatch_size`, `num_epochs`, …), for a yaml with a `critic:` section (PPO).
- `embedding.<key>=<val>` — the DAgger students' image embedding (its `augmentation`).
- A prefix the yaml has no section for (other than `env` and `evaluation`) is refused.
- `env.<key>=<val>` — env_cfg dataclass attributes (saved to
  `env_hydra_args.txt`).
- Bare `<key>=<val>` for top-level scalars: `rollout_horizon`,
  `save_interval`, `clip_actions`, `score_to_win`. The training budget is
  `algo_cfg.num_updates` — it belongs to the algorithm that spends it.

CLI flags: `--algorithm`, `--task`, `--task_module`, `--config_path`,
`--num_envs`, `--seed`, `--multi_gpu`, `--viz` (GUI; default headless), `--wandb`,
`--teacher_ckpt`, `--distill_modality`, `--amp`, `--experiment_name`,
`--resume`, `--init_policy_ckpt` (weights-only warm-start from a dex-rl
checkpoint; superseded by `--resume`), `--allow_missing_adr_state` (with
`--resume`: a program ADR task accepts a checkpoint whose sidecar records no
ADR level and restarts its curriculum; refused without the flag).

`--task_module` registers the external task and resolves its actual environment
config before selecting the runtime. Isaac Lab resolves automatic physics and
`renderer=rtx` using that config; RTX does not inherently require Kit. Task-defined
presets pass through the task's parser without a separate launcher whitelist.
MJWarp is Dextrah's supported Newton solver; accepting other task-defined Newton
presets here does not qualify those solvers for Dextrah training.

External task registration and env-config construction must work without Kit.
Register environment implementations by dotted entry point instead of eagerly
importing Kit-dependent code. A task with additional Kit dependencies declares
`requires_kit: bool = True` on its env config. That requirement participates in
automatic backend resolution, and Kit starts before the optional `finalize()`
hook and environment construction. An explicit OVRTX or OvPhysX backend combined
with a Kit requirement is rejected. Native configs may omit `requires_kit` when
physics, cameras and visualizers already express their runtime requirements.

An external module keeps Kit-dependent registration/config-constructor imports in
finalization or environment construction, and declares `requires_kit=True` if needed. Config finalizers must
not introduce an undeclared Kit dependency: startup rejects that change before
restarting, naming the task and the required declaration.

Saved selectors participate when resuming; current recipe and CLI selectors
override them. PBT resolves the recipient's config before deciding whether a
donor run config should be loaded, and never adopts donor selectors. Every path
validates the finalized config before distributed setup, including the guard
against runtime changes across Kit bootstrap. Select physics with task presets
such as `physics=newton_mjwarp` and rendering with `renderer=<preset>`. The training
CLI accepts neither `--physics` nor `--renderer`; some IsaacLab standalone demos
register those flags separately. The runtime also rejects
a programmatically supplied launcher `physics` override before scanning, since
it would replace the task's physics and solver settings after preset resolution.
Kit startup re-execs before native USD imports, then revalidates the resolved
configuration.

## Posttraining from a reposing teacher

The insertion posttrain recipes under `configs/train/` are launcher stage
chains ([stage chains](reference-recipes.md#stage-chains)): a DAgger BC stage on a
dex-rl cspace reposing teacher, then a PPO stage the launcher starts from the BC
checkpoint. The recipes leave the teacher `???`, so every launch names it. One
launch runs both:

```bash
python -m dextrah.training.launch --profile configs/local/osmo.toml --workflow_name <name> \
    --num_gpus 4 --memory 480Gi \
    --recipe_yaml configs/train/insertion/rizon_sharpa_insertion_posttrain_fmb.yaml \
    -- --wandb_project=<project> --teacher_ckpt=wandb:<entity>/<project>/<reposing-teacher-run>
```

Under OSMO the stages are the W&B runs `<workflow id>-bc` and `<workflow id>-ppo`
(grouped by workflow id), so the posttrained teacher plays with
`python scripts/rl/play.py --wandb_run name:<entity>/<project>/<workflow id>-ppo`
and feeds a distillation recipe as `--teacher_ckpt=wandb:<entity>/<project>/<workflow id>-ppo`.
`--stage ppo -- --init_policy_ckpt=wandb:<entity>/<project>/<workflow id>-bc` re-runs the PPO
stage alone from a finished BC run.
