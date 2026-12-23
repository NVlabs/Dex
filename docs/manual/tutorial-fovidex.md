# FOVI-Dex: foveated perceptive RL

Like [ADEPT](tutorial-adept.md), FOVI-Dex submits to a cluster; unlike ADEPT,
it needs no teacher, and it plays and deploys as
[Evaluate a checkpoint](tutorial-evaluate.md) and
[Zero-code deployment](tutorial-deploy.md) do.

FOVI-Dex trains a camera policy with reinforcement learning alone: no
demonstrations, and no state teacher to distill. Its camera is foveated. It
renders fine detail where the policy looks and coarse context around it into
one small image, and the policy moves that gaze as it acts. This tutorial
follows the **Rizon-Sharpa clutter lift**, picking the object an instruction
names out of the clutter on the table, from one training run to evaluation
and deployment.

**FOVI-Dex: Foveation enables efficient perceptive learning of dexterous
manipulation in simulation**, Blauch et al., Dex Manipulation Workshop, CoRL 2026:
[project](https://fovi-dex.github.io/) ·
[paper](https://fovi-dex.github.io/assets/paper.pdf).

```{raw} html
<figure class="dex-hero-media">
  <video controls playsinline preload="none" poster="https://fovi-dex.github.io/assets/fovi-dex-explainer.jpg" aria-label="The FOVI-Dex explainer film: the idea, the learning and the real robot">
    <source src="https://fovi-dex.github.io/assets/fovi-dex-explainer.mp4" type="video/mp4">
    <a href="https://fovi-dex.github.io/assets/fovi-dex-explainer.mp4">Watch the explainer</a>.
  </video>
  <figcaption><span>FOVI-DEX / EXPLAINER</span><span>The idea, the learning and the real robot</span></figcaption>
</figure>
<p class="dex-media-note">The project's explainer film, played from the <a href="https://fovi-dex.github.io/">project site</a>.</p>
```

The recipes here implement the paper's method on dex-rl and the program
environment; they are not the runs the paper reports.

## Before you begin

Run from the repository root with the [installation](installation.md) complete:
it installs what the foveated task adds, Isaac Lab's `fovi` extra (the foveated
camera), Dex's `foveated` extra (the frozen vision encoder) and dex-rl's
`language` extra (the instruction text encoder).

The run's Hugging Face account needs access to:

- **The foveated vision encoder**, in a private repository until its release is
  approved. Without access, [pretrain your own](#pretraining-your-own-foveated-encoder).
- **Meta's gated `facebook/dinov3-vits16plus-pretrain-lvd1689m`**, the encoder's
  base model. A fine-grained token also needs *Read access to contents of all
  public gated repos you can access*.

The `nvidia/Cosmos3-Edge` text encoder is public and fetched on first use. Both
vision encoders are Meta's DINOv3 or a FOVI fine-tune of it, used under the
[DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/);
[THIRD_PARTY.md](../../THIRD_PARTY.md) lists every third-party model the tasks fetch.

| Policy | Recipe in `configs/train/clutter_lift/` | What it sees |
|---|---|---|
| Foveated | `rizon_sharpa_clutter_lift_foveated_ppo.yaml` | one foveated image at its gaze, 64 vision tokens a frame |
| Foveated with touch | `rizon_sharpa_clutter_lift_tactile_foveated_ppo.yaml` | the same, plus the hand's TacMap maps (PhysX only) |
| Fixed-camera control | `rizon_sharpa_clutter_lift_fixed_camera_ppo.yaml` | the camera's whole 480x300 image, 570 tokens a frame |

Each recipe trains from scratch in one stage and names no teacher checkpoint.
The policy reads the foveated image's tokens together with the instruction and
acts for the robot and the gaze: PPO trains the robot's action, and the gaze is
cloned from a label the environment computes (dex-rl's `foveated_ppo`).

Check the workflow first with a two-iteration smoke run:

```bash
python -m dextrah.training.launch --smoke --num_gpus 1 \
  --recipe_yaml configs/train/clutter_lift/rizon_sharpa_clutter_lift_foveated_ppo.yaml
```

## 1. Train the foveated policy

The recipe's defaults are PhysX with Isaac RTX at 1248 environments a GPU.
Submit it to the cluster ([cluster runs](reference-cluster.md)):

```bash
python -m dextrah.training.launch --profile configs/local/osmo.toml \
  --pool <pool> --num_gpus 4 --cpu 60 --memory 480Gi \
  --workflow_name <foveated-label> \
  --recipe_yaml configs/train/clutter_lift/rizon_sharpa_clutter_lift_foveated_ppo.yaml \
  -- --wandb_project=<project>
```

Newton with its Warp renderer holds 4096 environments a GPU and learns the
task in a fraction of the time. Select it after `--`, with the batch sizes
that environment count needs (four minibatches a rollout):

```bash
python -m dextrah.training.launch --profile configs/local/osmo.toml \
  --pool <pool> --num_gpus 4 --cpu 60 --memory 480Gi \
  --workflow_name <foveated-newton-label> \
  --recipe_yaml configs/train/clutter_lift/rizon_sharpa_clutter_lift_foveated_ppo.yaml \
  -- physics=newton_mjwarp renderer=newton_renderer \
     env.sim.physics.collision_cfg.max_triangle_pairs=1000000 \
     algo_cfg.minibatch_size=6144 critic.minibatch_size=6144 \
     algo_cfg.micro_batch_size=6144 critic.micro_batch_size=6144 \
     --num_envs=4096 --wandb_project=<project>
```

The recipe's header lists the other renderer and dome-light choices, and
[physics and rendering](reference-physics.md) holds the selection rules.

**What to watch:** W&B logs training-rollout success as
`Info/in_success_region` and the ADR level as `Info/adr_num_increments` (50 at
the top of the task's ranges). Every 600 updates the run also evaluates
deterministically (`Eval/`) and uploads a video of what three environments'
policies see: the foveated image at the gaze.

**When to stop:** once the ADR level is 50 and success is flat. On four L40S
GPUs the Newton runs measured reached level 50 in 3.1 to 3.7 hours, and the one
PhysX run measured in about 14 hours. The recipe's 30000 updates would run for
days on either; cancel the workflow with `osmo workflow cancel`.

## 2. Evaluate it

A cluster run's id is its OSMO workflow id, printed at submission. Play it at
its trained ADR level; the task, checkpoint and backend come from the run:

```bash
python scripts/rl/play.py --wandb_run "name:<entity>/<project>/<foveated-label>-<N>" \
  --num_envs 16 --num_episodes 10 --track in_success_region
```

[Evaluate a checkpoint](tutorial-evaluate.md) covers viewers, local
checkpoints and other ADR levels.

## 3. Deploy it

The foveated task declares a deployment plan, so the run deploys from a
machine YAML like any student ([zero-code deployment](tutorial-deploy.md)).
Copy the Rizon-Sharpa sim template and name the run in the copy
(`wandb.entity`, `wandb.project`, `wandb.run`):

```bash
mkdir -p configs/local
cp configs/deploy/program_rs_sim.yaml configs/local/deploy-fovidex.yaml
python -m dextrah.deployment.launch --config configs/local/deploy-fovidex.yaml --print-plan --seed 42
python -m dextrah.deployment.launch --config configs/local/deploy-fovidex.yaml \
  --num_episodes 20 --seed 42 --lockstep step
```

On the sim plant the camera sends its whole frame and the policy samples the
foveated image out of it at its gaze.

[DEPLOYMENT.md](../../src/dextrah/deployment/DEPLOYMENT.md) ("A foveated run")
covers the sampling and the caches the robot process needs.

## Controls and variants

- **Uniform active control.** The foveated recipe with its sampling made
  uniform: the same image size, encoder and gaze, without the fovea. Raise the
  retina's magnification constant after `--`, on any of the commands above:

  ```bash
  python -m dextrah.training.launch --smoke --num_gpus 1 \
    --recipe_yaml configs/train/clutter_lift/rizon_sharpa_clutter_lift_foveated_ppo.yaml \
    -- env.foveated_camera.cmf_a_deg=1000
  ```

  The recipe's own value is 3.48 degrees; smaller foveates harder.
- **Fixed-camera control.** The same task without a gaze, from the camera's
  whole image through a standard DINOv3. It fits 208 environments a GPU on
  PhysX with Isaac RTX where the foveated recipe fits 1248. Its encoder is the
  gated `facebook/dinov3-vits16plus-pretrain-lvd1689m` itself, so it needs the
  same Meta approval as the foveated recipe.
- **Touch.** The tactile recipes add the hand's TacMap maps to either camera
  policy. The TacMap sensor is a PhysX ray caster, so they refuse
  `physics=newton_mjwarp`. Touch on Newton, through hydroelastic contact,
  will be added in a future release.
- **State teacher.** `rizon_sharpa_clutter_lift_teacher.yaml` trains the same
  lift from privileged state. The foveated recipe does not use it; it is a
  reference for what the task allows.

All take the same commands as above with their recipe path.

## Tasks, agents and implementation

- Task: [clutter lift](../../src/dextrah/envs/rizon_sharpa/clutter_lift/), with
  its ids in `gym_setup.py`, observation layouts and `agents/` YAMLs.
- Programs: [foveated](../../src/dextrah/tasks/foveated_clutter_lift.py),
  [fixed camera](../../src/dextrah/tasks/fixed_camera_clutter_lift.py),
  [state teacher](../../src/dextrah/tasks/clutter_lift.py).
- Foveated vision: the [camera](../../src/dextrah/nodes/scene/foveated_camera.py),
  the [gaze](../../src/dextrah/nodes/gaze.py), the
  [frozen encoder](../../src/dextrah/nodes/frozen_vision_encoder.py) and the
  [deployed sampler](../../src/dextrah/sensors/retina_sampler.py).
- Recipes and their backends: the
  [recipe reference](reference-recipes.md).

## Pretraining your own foveated encoder

Until the pretrained encoder is released, you can fine-tune your own with
[FOVI](https://github.com/nblauch/fovi)'s training workflow, which Dex does not set
up. Ours follows this FOVI recipe on ImageNet-1k; other datasets work too:

```bash
python scripts/train.py --config-name dinov3_warped_grid_multi_cmf \
  logging.use_wandb=0 logging.base_fn=<run-name>
```

Pass the run's folder after `--` as
`env.frozen_vision_encoder.weights=/abs/path/to/<run-name>`, keeping the recipe's
retina grid. The run records the folder's path, so keep the folder unchanged at
that path wherever the run trains, plays or deploys; a cluster job sees it
through `--mount` ([assets and mounts](reference-cluster.md#assets-and-mounts)).
Your encoder stays under the DINOv3 License.

This is the last tutorial. [Architecture](architecture.md) explains what the
tutorials build on, and the [command reference](reference.md) holds the
launchers' commands.
