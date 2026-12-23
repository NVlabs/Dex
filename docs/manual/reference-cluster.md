# Cluster runs

Submitting recipes to OSMO, and training a recipe stage on another training host.

Submission is the launch CLI's default mode. The job runs Isaac Lab's public image, which
`deps.toml` pins by digest ([README.md, Container](../../README.md#container)), and clones this
checkout's HEAD into it, with the `deps.toml` repos at the commits the submission pins
(`src/dextrah/osmo/`). So push first: the launcher refuses a HEAD that is on no branch of
origin, and uncommitted edits to tracked files (`--allow_dirty` submits anyway, and the job
runs the pushed HEAD). The recipe itself ships with the job, so its own edits take effect
without a push. A site profile names the pool and priority (`--pool` and `--priority` override
them), the image repository, the W&B entity and the OSMO credentials. Set these in your
git-ignored copy, `configs/local/osmo.toml`, following the copy step in
[README.md, Training on an OSMO cluster](../../README.md#training-on-an-osmo-cluster);
register the credentials in
[README.md, Setup](../../README.md#setup-once) once. An edited tracked profile makes
submission refuse, so keep site-specific changes in the ignored copy.
`OSMO_WORKFLOW_ID` becomes the log dir and wandb run id, and the job's
`workspace-snapshot.yaml` (the image and every clone's commit), checkpoints and configs
upload to W&B.

## Optional Hugging Face authentication

Public asset trees and checkpoint bundles need no token. For authenticated downloads,
register a Hugging Face token as an OSMO credential; `<token-file>` is a local file
containing the token:

```bash
osmo credential set hf-token --type GENERIC --payload-file token=<token-file>
```

Add `--hf_token` before `--` in the launch command to mount that credential.
Submission refuses a requested token that is not registered. Jobs with no Hugging Face
asset or checkpoint roots mount no token, even with the flag. Jobs that read those roots
always get a writable Hugging Face cache, including PBT jobs.

## Submitting

```bash
# one recipe, 3 seeds
python -m dextrah.training.launch --profile configs/local/osmo.toml --pool <pool> \
    --num_gpus 4 --memory 480Gi --workflow_name ka_teacher --seeds 3 \
    --recipe_yaml configs/train/lift/kuka_allegro_lift_teacher.yaml \
    -- --wandb_project=<project>

# PBT: one job per policy (pbt.num_policies)
python -m dextrah.training.launch --profile configs/local/osmo.toml --pool <pool> \
    --num_gpus 8 --memory 900Gi --workflow_name rs_reposing_dex_rl_pbt16 \
    --recipe_yaml configs/train/cspace_reposing/rizon_sharpa_reposing_pretrain_pbt.yaml \
    --pbt --pbt_root <shared-mount>/$USER/workspace_dextrah_pbt/<sweep> \
    -- --wandb_project=<project>
```

`python -m dextrah.osmo --profile ... --num_gpus N --workflow_name NAME -- <command>`
submits a command that is not a recipe the same way.

`--pool` selects another pool your account can use; otherwise the profile's pool is used.
Workflow names start with a letter and contain letters, digits, `-` and `_`.
`--dry-run` prints the job specs without submitting them. It fetches origin and needs
network access and a pushed HEAD, but checks neither OSMO login nor credentials.
It also does not catch a missing `--wandb_project` or `--teacher_ckpt`: training
refuses those at startup.

## GPU and memory requests

These requests describe the release recipes' cluster runs on L40S GPUs. Always pass
`--memory`: the profile's 200Gi default is below the measured requests. OSMO caps
memory at a job's share of a node: on an 8-GPU node with 988Gi, a 4-GPU job gets
about 490Gi. The FMB student request therefore needs a 4-GPU node.

| Step | `--num_gpus` | `--memory` | Sizing notes |
|---|---|---|---|
| KA / RS lift teacher | 4 | 480Gi | Droid: not measured |
| KA / RS lift stereo student | 4 | 480Gi | Droid: not measured |
| Reposing PBT | 8 per policy | 900Gi per policy | RS: 16 policies / 128 GPUs; KA: 8 policies / 64 GPUs |
| Insertion post-training (BC then PPO) | 4 | 480Gi | One job runs both stages |
| FMB student | 4 | 800Gi | Use 4-GPU nodes |
| Newton twins | Same as PhysX, except 4 per policy for PBT | Not measured | Start with the PhysX twin's request or the 4-GPU rows |
| Clutter lift teacher and camera policies | Not measured | Not measured | Each recipe header states its envs per GPU |

Recipe names and teacher inputs are listed in [Release recipes](../../README.md#release-recipes).
The [Newton twins](reference-physics.md#newton-twins) use `physics: newton_mjwarp`
and need the [Newton prerequisite](reference-physics.md#newton-reposing-prerequisite).

The RS insertion chains other than `fmb` keep evaluation video on. At 4096
environments (all but `lw_test_tube`, which uses 512), pass
`-- evaluation.video.enabled=false`: loading an RS scene that size with video can
exceed 480Gi. The RS visuotactile FMB student already trains with evaluation video
off; play its checkpoint to record video.

## Run names

The cluster run id is its OSMO workflow id, printed at submission and listed by
`osmo workflow list`. OSMO appends `-<N>` to the workflow name: `-1` for its first
submission, counting up on resubmission. Metrics are at `<entity>/<project>/<run id>`
in W&B.

`--seeds <S>` with S > 1 adds `-seed_<i>` and `--pbt` adds `-policy_<i>` before
OSMO's suffix, such as `<name>-policy_3-1`. A chain logs one run per stage,
`<id>-bc` and `<id>-ppo`. Use those ids in
[checkpoint references](../../README.md#run-references).

## PBT shared mount

PBT is cluster-only, one job per policy. A PBT recipe without `--pbt` runs as one
plain job with PBT off; `--local --pbt` also runs one plain run. Select a pool whose
nodes share a filesystem and use a new `<sweep>` directory per population:

```bash
--pool <pool> --pbt --pbt_root <shared mount>/$USER/workspace_dextrah_pbt/<sweep>
```

For PBT, `--pbt_root` must be on a shared filesystem with coherent
cross-host advisory locking (`flock`). Both the launcher and training worker
hold policy-specific locks; all nodes must observe them to prevent duplicate
owners from modifying the same snapshots. NFS mounts using `nolock`,
`local_lock=flock`, or `local_lock=all`, and filesystems with only host-local locks,
are unsupported. Hostname/PID records cannot replace this mutual exclusion.
Before using a new mount, hold `flock -x <shared-path>/pbt-lock-probe sleep 60`
on one node and run `flock -n <shared-path>/pbt-lock-probe true` on a second:
the second command must fail while the first holds the lock and succeed after
it releases it. A single-node check cannot establish cross-host coherence.
Get two nodes with two whole-node jobs, then run one probe command in each:

```bash
python -m dextrah.osmo --profile configs/local/osmo.toml --pool <pool> \
    --num_gpus <GPUs per node> --workflow_name flock_probe --seeds 2 -- sleep 1h
osmo workflow exec flock_probe-seed_1-<N> main   # and flock_probe-seed_2-<N>
```

## Assets and mounts

Data kept out of the repo reaches the job as a mount: the recipe's `mounts:` list, then any
`--mount` on the command line, each `swift://bucket/path/:dex/<path>` — the job
stages the URL as an OSMO input and links it at that path under the container's workspace root
before training starts (an absolute path is taken as-is; the recipe never spells out where the
workspace lives). The shipped recipes mount nothing: they read published trees. A destination
must not already exist as a real directory in the cloned repo, so bucket-sourced task assets
need their own subdirectory. Mounts are ignored by `--local`, where the
assets are expected in place. Mount destinations must be distinct and non-nested
after resolving relative paths under the workspace; a CLI mount cannot shadow a
recipe input.

An asset's dataset, full commit and folder are part of the experiment's identity.
To change its contents, upload a new commit and update the recipe's pin. Dataset
history is append-only so recorded runs remain reproducible.

## Retries

Cluster launches retry a failed training subprocess ten times by default. That
means at most eleven simulator process launches and five minutes of 30-second
backoff per training run, in addition to the accelerator time consumed by each
attempt; a `stages:` chain multiplies both by its stage count, since the budget
is per stage. Every retry starts a fresh process and resumes from the newest
complete checkpoint written by this run (`--resume`); a chain stage resumes only
from checkpoints under its own train dir and newer than its own start, and a stage that exhausts its retries aborts the
chain. Pass `--retries N` to change the number of retries after the initial
launch, or `--retries 0` to disable them. Local and smoke runs default to zero
retries. Ctrl-C/SIGINT stops the launcher with status 130 and does not trigger a
retry or a pending PBT mutation restart. A pending PBT request remains
available if the user explicitly launches that policy again.

This recovers process-level native/CUDA failures while the OSMO task and its
local checkpoint files survive. It cannot recover loss of the whole task or
node; resubmit that job instead.

Only a demonstrably interrupted current-format PyTorch ZIP write is skipped in
favor of the prior complete checkpoint. An unreadable file, a completed but
corrupt archive, or a non-PyTorch file matching `last_*.pth` fails the retry
with its path instead of silently selecting older state; those cases indicate
a storage or configuration problem that needs attention.

The split to remember: **config ships from your local checkout** (the CLI
sends the recipe file with the job, so recipe edits take effect immediately),
while **code comes from your pushed HEAD**, cloned into the public image at job
start. Select physics and rendering through
trailing overrides ([physics and rendering](reference-physics.md)); evaluation and video
settings remain experiment choices. The CLI uses `--workflow_name` verbatim (OSMO requires it
to start with a letter and suffixes resubmissions `-N`) and types the GPU
count once for both the node request and torchrun.

## Launch template

`osmo_launch_template.sh` records one launch per experiment. Copy it to
`experiments/` (gitignored), fill its `REPLACE_ME` fields and set `NUM_GPUS` and
`MEMORY` from [GPU and memory requests](#gpu-and-memory-requests). `POOL` is the
profile's pool unless you choose another. For a student or chain, add
`--teacher_ckpt=<run reference>` to `EXTRA_OVERRIDES`. The template dry-runs by
default; `--submit` submits. It always passes `--seeds`, so it launches non-PBT
recipes only.

## Training a recipe stage on dex-scale

DexScale does not call this API: [Scale with DexScale](tutorial-dexscale.md) shows how a recipe
stage reaches DexScale through its own integration.

[`dextrah.training.stage_source`](../../src/dextrah/training/stage_source.py)
exposes the existing recipe to another training host. The host names the recipe,
stage and checkpoint inputs; it does not copy the recipe or add dex-scale keys.
The API resolves one stage without launching workers. For example, resolve a flat
student recipe with:

```python
from dextrah.training.stage_source import resolve_stage

source = resolve_stage(
    "configs/train/lift/kuka_allegro_lift_distill_stereo.yaml",
    None,
    inputs={"teacher_ckpt": "/abs/path/to/teacher.pth"},
)
```

Resolution uses the native launcher's merge rules and training parser; trailing
tokens win. `source` carries the algorithm, distillation modality, Hydra tokens
and checkpoint references. The host reads task, agent config, per-process env count
and asset roots from `load_recipe` at construction. Passthrough overrides of
`--task`, `--config_path`, `--num_envs` and `--asset_tree`, including plain `key=value`
spellings, are refused so resolution validates the same task, agent path and asset
roots the host reads. For a named stage from a chain recipe, supply its required
handoff checkpoint in `inputs`. The native launcher owns execution of whole chains.

Run identity belongs to the host: recipe `seed`, `experiment_name`, `wandb_project`
and `wandb_tags` values are omitted for external resolution, and explicitly passing
those flags is refused. Mount provisioning belongs to the experiment/job; resolution checks
native asset/mount conflicts but neither stages mounts nor verifies their presence.
It does not download checkpoints.

The worker loads the recipe's agent yaml, then calls
`prepare_task` with that authored config, the stage's asset roots, the local resume
checkpoint (or `None`) and environment tokens. Preparation registers and validates
the task and binds the trees before any env-cfg factory runs. The host calls
`asset_inputs.consume_inputs` with the returned
`RunAssets`, its identity-agreement callback and a private snapshot directory
kept alive through algorithm assembly. This is the native checkpoint resolver;
`ConsumedInputs.algorithm_config(exp)` makes the algorithm load the copied files.
The callable returned by `env_cfg_finalizer` takes the same consumed inputs,
the local resume checkpoint and environment tokens, and runs
after overrides, immediately before environment construction. This shares native
layout checks, teacher ADR pinning and the
validate → record → freeze lifecycle used by native training.
An explicit `env.starting_adr_increments` freezes the student at that start instead
of the teacher's level. A student cannot override `env.enable_adr_advancement`.
A PPO stage does not consume a passthrough teacher.

An unsynchronised collector fleet passes `fleet_synchronised=False`: advancing
ADR or independent curriculum tracks are refused by name. Pin the curriculum
or use native training; setting this flag true requires the host to synchronise
curriculum state across its fleet. The finalizer checks a resumed checkpoint's
layouts before environment construction; native checkpoint saves retain live
ADR state and frozen-port samples.

Unfilled `???` values, unknown or uncarried flags (including `--resume` and
`--task_module`), empty task IDs or checkpoint references, recipes outside
`configs/train/`, invalid handoffs and enabled PBT fail during source resolution.
Unknown task IDs fail in worker preparation, before environment construction.
Process placement and run-identity flags belong to the host and are refused in
source passthrough. This is a training API; native play/evaluation uses its
existing checkpoint replay path. Native launches
and native resume continue through the ordinary launcher.

## Retained-stage reconstruction

Reuse requires the same environment count and spacing; a changed grid is rejected before
replication. Use a fresh simulation to change the layout.

With the optional Isaac Lab stage-reuse patch, environment reconstruction inside
`SimulationContext.reuse_stage()` keeps the simulation's existing clone plan and
uses native replication's reuse path. Fresh environment wrappers and task graphs
are still constructed. Ordinary standalone construction does not require the patch.
Changing physical assets requires a patch version exposing
`SimulationContext.reuse_stage(scene_edit=callback)`: the callback authors replacement
USD prims before environment reconstruction. This boundary supports headless PhysX
only. A patch without that argument requires a fresh simulation for asset changes;
simply changing an asset config does not replace retained USD prims.
