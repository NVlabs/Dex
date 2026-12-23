# ADEPT: pre-train, post-train, distill

This tutorial submits to a cluster as [Launch on a cluster](tutorial-scale.md)
does and hands teacher checkpoints on as [Teacher to student](tutorial-chain.md)
does.

ADEPT learns reposing first, transfers that behavior through behaviour cloning
(BC) and PPO post-training, then distills a perceptive policy. This tutorial
follows **Rizon-Sharpa FMB insertion** through those three stages, from a
reposing population to a vision or visuotactile student.

**ADEPT: Accelerating Dexterity via Pre-Training and Post-Training using
Reinforcement Learning**, Lee et al., CoRL 2026:
[paper](https://arxiv.org/abs/2608.19182) ·
[project](https://adept-dexterity.github.io/) ·
[citation](../../CITATION.cff).

These are maintained dex-rl/program-environment recipes, **not established
reproductions of the paper's runs**: the source revisions that produced those
runs have not been established. **Dish-rack placement from the paper is not a
maintained recipe here.** See [implementation and paper scope](#implementation-and-paper-scope).

```{raw} html
<div class="dex-gallery dex-gallery-pairs">
  <figure>
    <video controls playsinline preload="none" poster="https://adept-dexterity.github.io/assets/gallery/reposing__rizon_sphere_large-poster.jpg" aria-label="Rizon arm with a Sharpa hand reposing a sphere in simulation">
      <source src="https://adept-dexterity.github.io/assets/gallery/reposing__rizon_sphere_large.mp4" type="video/mp4">
      <a href="https://adept-dexterity.github.io/assets/gallery/reposing__rizon_sphere_large.mp4">Watch the reposing teacher</a>.
    </video>
    <figcaption><span class="dex-eyebrow">1 · PRE-TRAIN</span><strong>Reposing teacher</strong><span>Rizon–Sharpa reposing a sphere · simulation.</span><a href="#pre-train-a-reposing-population">Pre-train a reposing population ↓</a></figcaption>
  </figure>
  <figure>
    <video controls playsinline preload="none" poster="https://adept-dexterity.github.io/assets/gallery/ptfmb__rizon_seed222-poster.jpg" aria-label="Rizon arm with a Sharpa hand inserting a peg in simulation">
      <source src="https://adept-dexterity.github.io/assets/gallery/ptfmb__rizon_seed222.mp4" type="video/mp4">
      <a href="https://adept-dexterity.github.io/assets/gallery/ptfmb__rizon_seed222.mp4">Watch the post-trained insertion teacher</a>.
    </video>
    <figcaption><span class="dex-eyebrow">2 · POST-TRAIN</span><strong>FMB insertion teacher</strong><span>Rizon–Sharpa after post-training · simulation.</span><a href="#post-train-an-fmb-insertion-teacher">Post-train an FMB insertion teacher ↓</a></figcaption>
  </figure>
  <figure>
    <video controls playsinline preload="none" poster="https://adept-dexterity.github.io/assets/gallery/visfmb__rizon_seed222-poster.jpg" aria-label="Rizon arm with a Sharpa hand inserting a peg in a domain-randomized simulated scene">
      <source src="https://adept-dexterity.github.io/assets/gallery/visfmb__rizon_seed222.mp4" type="video/mp4">
      <a href="https://adept-dexterity.github.io/assets/gallery/visfmb__rizon_seed222.mp4">Watch the vision student</a>.
    </video>
    <figcaption><span class="dex-eyebrow">3 · DISTILL</span><strong>Vision student</strong><span>Rizon–Sharpa FMB insertion in a domain-randomized scene · simulation.</span><a href="#distill-a-perceptive-fmb-student">Distill a perceptive FMB student ↓</a></figcaption>
  </figure>
  <figure>
    <video controls playsinline preload="none" poster="https://adept-dexterity.github.io/assets/results/adept-flexiv-fmb-poster.jpg" aria-label="Real Rizon arm with a Sharpa hand completing an FMB insertion, real time">
      <source src="https://adept-dexterity.github.io/assets/results/adept-flexiv-fmb.mp4" type="video/mp4">
      <a href="https://adept-dexterity.github.io/assets/results/adept-flexiv-fmb.mp4">Watch the real-robot result</a>.
    </video>
    <figcaption><span class="dex-eyebrow">ADEPT RESULT · REAL ROBOT</span><strong>Visuotactile student</strong><span>Rizon–Sharpa FMB insertion in 5 seconds, real time: a result of the ADEPT work.</span><a href="https://adept-dexterity.github.io/">ADEPT project ↗</a></figcaption>
  </figure>
</div>
<p class="dex-media-note">Recordings from the ADEPT project website: three simulation rollouts, one per stage, and one real-robot result of the ADEPT work. The recipes on this page train in simulation and are not established reproductions of these runs.</p>
```

## Before you begin

Run from the repository root with the [installation](installation.md) complete.
Replace angle-bracket placeholders with your pool, shared filesystem, project
and checkpoint references. Pretraining uses the launcher's cluster fan-out;
follow [cluster runs](reference-cluster.md) for image setup, GPU and memory
requests, and [PBT shared-mount requirements](reference-cluster.md#pbt-shared-mount).
All commands below use the cluster [submission command](../../README.md#submitting)
with the published [GPU and memory requests](reference-cluster.md#gpu-and-memory-requests).
The timing estimates below describe that cluster schedule.

For a short validation run, use `--smoke --num_gpus 1` in place of the cluster
options; smoke does not run a PBT population. Post-training and student smokes
still need `--teacher_ckpt`. Smoke checks the workflow, not the full training
budget or the paper's results.

| Stage | Rizon-Sharpa recipe | Input → output |
|---|---|---|
| Pre-train | `configs/train/cspace_reposing/rizon_sharpa_reposing_pretrain_pbt.yaml` | primitives → reposing teacher |
| Post-train | `configs/train/insertion/rizon_sharpa_insertion_posttrain_fmb.yaml` | reposing teacher → BC → PPO insertion teacher |
| Distill | `configs/train/insertion/rizon_sharpa_insertion_distill_posttrain_fmb_vision.yaml` or `rizon_sharpa_insertion_distill_posttrain_fmb_visuotactile.yaml` in the same folder | post-trained PPO teacher → perceptive insertion student |

Every post-training and distillation launch supplies its teacher explicitly;
the YAMLs leave `teacher_ckpt: ???`. Keep the checkpoint's metadata sidecar
intact. References may be local paths or `wandb:<entity>/<project>/<run>`.
Take run ids as in [run naming](reference-cluster.md#run-names).

W&B logs training-rollout success as `Info/in_success_region` and ADR level as
`Info/adr_num_increments` (50 at the top of every release task's range).
Reposing, both post-training stages and the FMB students also log periodic
deterministic evaluation as `Eval/Info/in_success_region`.
Leave `--teacher_ckpt` on its default `#latest`. For student distillation, take
the PPO teacher checkpoint at the top of its ADR range: the student pins its
ADR to that checkpoint's level. The post-training recipe instead declares
its own starting ADR levels for BC and PPO.
The other checkpoint selectors, `#best` and `#best:<group>`, are listed in
[Teacher to student](tutorial-chain.md#2-distill-a-stereo-student).

## Start from a published checkpoint

To skip a stage, download a trained checkpoint from the
[`nvidia/ADEPT`](https://huggingface.co/nvidia/ADEPT) Hugging Face repository
and pass it as the teacher. Like the recipes, these checkpoints are not the
paper's runs.

A Rizon-Sharpa checkpoint records the version of the robot model it trained
with, and a launch refuses one recorded for another version. All three folders
load on this release: `adept-pretrained` and `adept-post-trained-2` match its
Rizon-Sharpa robot.

| Folder | Checkpoint | Start at |
|---|---|---|
| `adept-pretrained` | Rizon-Sharpa reposing teacher, its best checkpoint at ADR level 50 | [post-training](#2-post-train-an-fmb-insertion-teacher) |
| `adept-post-trained-2` | Rizon-Sharpa FMB insertion teacher after post-training, its latest checkpoint | [distillation](#3-distill-a-perceptive-fmb-student) or playback |
| `adept-post-trained-1` | Kuka-Allegro FMB insertion teacher after post-training, its latest checkpoint | distillation or playback |

Kuka-Allegro has no published reposing checkpoint: start its chain with
pre-training, or start at distillation from `adept-post-trained-1`.

The repository is gated: downloading needs a Hugging Face account that has been
granted access to it, logged in with `hf auth login` or through `HF_TOKEN`. A
fine-grained token must also be allowed to read the repository. Without access
the download fails. Download the folders you start from:

```bash
hf download nvidia/ADEPT --include 'adept-pretrained/*' --local-dir <adept-dir>
hf download nvidia/ADEPT --include 'adept-post-trained-2/*' --local-dir <adept-dir>
hf download nvidia/ADEPT --include 'adept-post-trained-1/*' --local-dir <adept-dir>
```

Each folder holds `nn/<checkpoint>.pth`, its metadata sidecar
`nn/<checkpoint>_meta.pkl` and the run's `configs/dex_rl_exp.yaml`. Keep the
three together: a launch reads the observation contract from the sidecar and
the network from the run configuration, and refuses the checkpoint without
them. A downloaded checkpoint is used as named; the `#latest` and `#best`
selectors apply only to `wandb:` references.

The commands below train on the local GPU. A cluster job reads files only from
its container, through a [mount](reference-cluster.md#assets-and-mounts).

Post-train from the reposing teacher, BC and then PPO as in
[post-training](#2-post-train-an-fmb-insertion-teacher):

```bash
python -m dextrah.training.launch --local --num_gpus 1 \
  --recipe_yaml configs/train/insertion/rizon_sharpa_insertion_posttrain_fmb.yaml \
  -- --wandb_project=<project> \
  --teacher_ckpt=<adept-dir>/adept-pretrained/nn/best_adr50_t03b6_rs_reposing_rnd_pbt16-policy_6.pth
```

Distill a post-trained teacher into a vision student. The student pins its ADR
level to the teacher's, read from the sidecar:

```bash
python -m dextrah.training.launch --local --num_gpus 1 \
  --recipe_yaml configs/train/insertion/rizon_sharpa_insertion_distill_posttrain_fmb_vision.yaml \
  -- --wandb_project=<project> \
  --teacher_ckpt=<adept-dir>/adept-post-trained-2/nn/latest_rizon_sharpa_insertion_posttrain_fmb_ppo.pth

python -m dextrah.training.launch --local --num_gpus 1 \
  --recipe_yaml configs/train/insertion/kuka_allegro_insertion_distill_posttrain_fmb_vision.yaml \
  -- --wandb_project=<project> \
  --teacher_ckpt=<adept-dir>/adept-post-trained-1/nn/latest_kuka_allegro_insertion_posttrain_fmb_ppo.pth
```

For the Rizon-Sharpa visuotactile student, use
`rizon_sharpa_insertion_distill_posttrain_fmb_visuotactile.yaml` with the same
teacher.

Play a post-trained teacher:

```bash
python scripts/rl/play.py --task Dextrah-RizonSharpa-Cspace-FMB-Program \
  --checkpoint <adept-dir>/adept-post-trained-2/nn/latest_rizon_sharpa_insertion_posttrain_fmb_ppo.pth \
  env.starting_adr_increments=50 \
  --num_envs 4 --num_episodes 10 --track in_success_region
```

For Kuka-Allegro, use `--task Dextrah-KukaAllegro-Cspace-FMB-Program` and the
`adept-post-trained-1` checkpoint. Local playback does not read the ADR level
from the sidecar, so `env.starting_adr_increments=50` plays at the level the
checkpoint was saved at ([play a local checkpoint](tutorial-evaluate.md#play-a-local-checkpoint)).
Put `env.*` overrides before `--track`, which takes every word after it up to the next option.

## 1. Pre-train a reposing population

The recipe declares the population size. PBT trains one cluster job per policy:

```bash
python -m dextrah.training.launch --profile configs/local/osmo.toml --pool <pool> --num_gpus 8 --memory 900Gi \
  --workflow_name <pretrain-label> --pbt --pbt_root <shared-path>/<sweep> \
  --recipe_yaml configs/train/cspace_reposing/rizon_sharpa_reposing_pretrain_pbt.yaml \
  -- --wandb_project=<project>
```

**When to stop:** policies take off a few hours after they start. The
750000-update budget would run for weeks, so stop the population once
`PBT/best_objective` (on any policy's run) stops rising, typically after one to
three days. Cancel every `<pretrain-label>-policy_<i>-<N>` workflow together with
`osmo workflow cancel`, since a cancelled policy stays ranked in the population.

**Hand off:** use the run of the policy named by `PBT/best_policy` as the
reposing teacher, for example
`wandb:<entity>/<project>/<pretrain-label>-policy_<best>-<N>`.
The [PBT implementation guide](../../src/dextrah/training/pbt/PBT.md) describes
the population algorithm.

## 2. Post-train an FMB insertion teacher

One launch runs BC and then PPO. The launcher hands BC's final checkpoint to
PPO as `init_policy_ckpt`; PPO's agent config owns its critic warm-up.

```bash
python -m dextrah.training.launch --profile configs/local/osmo.toml --pool <pool> --num_gpus 4 --memory 480Gi \
  --workflow_name <posttrain-label> \
  --recipe_yaml configs/train/insertion/rizon_sharpa_insertion_posttrain_fmb.yaml \
  -- --wandb_project=<project> --teacher_ckpt=wandb:<entity>/<project>/<pretrain-label>-policy_<best>-<N>
```

The chain logs one run per stage under
`logs/dex_rl/<recipe stem>/{bc,ppo}/`. `--stage ppo` reruns one stage alone;
follow [stage chains](reference-recipes.md#stage-chains) for its inputs.

**When to stop:** let BC finish its 40000 updates, which take a few hours.
Normal completion writes the `final_checkpoint.txt` handoff that PPO needs.
PPO's 200000 updates would take about ten days. Cancel the workflow once
the `-ppo` run's success is flat, typically two to three days in.

**Hand off:** the chain's PPO run is the insertion teacher for the next stage,
`wandb:<entity>/<project>/<posttrain-label>-<N>-ppo`. Use the workflow id
printed at submission for `<posttrain-label>-<N>`.

## 3. Distill a perceptive FMB student

Distill the post-trained PPO teacher directly into the vision student:

```bash
python -m dextrah.training.launch --profile configs/local/osmo.toml --pool <pool> --num_gpus 4 --memory 800Gi \
  --workflow_name <student-label> \
  --recipe_yaml configs/train/insertion/rizon_sharpa_insertion_distill_posttrain_fmb_vision.yaml \
  -- --wandb_project=<project> --teacher_ckpt=wandb:<entity>/<project>/<posttrain-label>-<N>-ppo
```

For the visuotactile student, use
`configs/train/insertion/rizon_sharpa_insertion_distill_posttrain_fmb_visuotactile.yaml`
in the same command, with the same post-trained PPO teacher. That recipe's
task selects the TacMap sensor alongside camera observations.

**When to stop:** cancel the vision student's cluster workflow once its success
is flat, or let it run its 150000 updates.

**Hand off:** use the student's checkpoint to
[evaluate the trained policy](tutorial-evaluate.md), then follow
[deployment from its recorded plan](tutorial-deploy.md). The
[evaluation reference](reference-evaluation.md) describes playback and run artifacts.

## Kuka-Allegro equivalents

Use the same three-stage sequence with these recipes; pretraining lives in
`configs/train/cspace_reposing/`, the other two in `configs/train/insertion/`.

| Stage | Kuka-Allegro recipe |
|---|---|
| Pre-train | `kuka_allegro_reposing_pretrain_pbt.yaml` |
| Post-train | `kuka_allegro_insertion_posttrain_fmb.yaml` |
| Distill | `kuka_allegro_insertion_distill_posttrain_fmb_vision.yaml` |

## Tasks, agents and implementation

Task folders hold `program_env_cfg.py`, `gym_setup.py`, observation layouts and
`agents/` YAMLs. Each recipe's `config_path` selects the exact agent:

- Reposing: [KA](../../src/dextrah/envs/kuka_allegro/cspace_reposing/),
  [RS](../../src/dextrah/envs/rizon_sharpa/cspace_reposing/).
- Insertion: [KA FMB](../../src/dextrah/envs/kuka_allegro/insertion/fmb/),
  [RS families and shared agents](../../src/dextrah/envs/rizon_sharpa/insertion/).
- Programs: [reposing](../../src/dextrah/tasks/cspace_reposing.py),
  [insertion](../../src/dextrah/tasks/insertion.py),
  [insertion scene](../../src/dextrah/tasks/insertion_scene.py),
  [student parts](../../src/dextrah/tasks/student_parts.py).
- Cold specifications: [reposing](../../src/dextrah/program/specs/reposing.py),
  [insertion](../../src/dextrah/program/specs/insertion.py).

## Implementation and paper scope

The maintained code uses dex-rl and the program environment instead of the
paper-era rl_games/graph stack. Checkpoints, observation layouts and deployment
plans follow the current artifact contracts; old runs require their recorded
source revision.

The existing `legacy-graph-env-final` tag (`c756533e4`) holds the predecessor
`configs/train/graph_env/adept_*.yaml` recipes. It is a historical implementation
reference, not a paper reproduction revision.

The same task folders also hold later experiments: contact-gated KA pretraining,
contact-penalty variants, RS ADR ablations, and post-training on bookshelf/shoe,
test-tube, motor-rotor and plug/socket tasks. `_newton` recipes are backend
variants, not paper reproduction settings. Their contact settings and
prerequisites are described in the
[physics reference](reference-physics.md#newton-reposing-prerequisite).

Next: [FOVI-Dex](tutorial-fovidex.md) trains a camera policy in one stage, with
no teacher.
