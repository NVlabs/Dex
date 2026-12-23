# Dex

<p align="right">
  <a href="https://www.nvidia.com/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/nvidia-logo-white.svg">
      <img src="docs/assets/brand/nvidia-logo.svg" alt="NVIDIA" width="144">
    </picture>
  </a>
</p>

![Dex — trained to deployed, with Rizon–Sharpa lift in PhysX and Newton simulation and the student's left camera view](docs/assets/readme/dex-banner.svg)

**Compose the task. Train the policy. Deploy the run.**

Dex trains policies for dexterous robot manipulation in Isaac Lab with DexRL.
Teachers learn from simulator state; students learn to act from cameras and tactile
images. A trained student deploys against a simulated robot from its saved run.

Tasks are programs of small nodes connected in a pull graph. Training and deployment
rebuild the same program, so adding a task needs no new deployment code. The graph
engine, `dex_tensors`, ships in this repository under `src/`.

Dex was developed by the [Dex team](https://research.nvidia.com/labs/dex-robotics/) at NVIDIA.

[**Documentation**](https://nvlabs.github.io/Dex/) ·
[**Get started**](docs/manual/installation.md) ·
[**Tutorials**](docs/manual/tutorials.md) ·
[**Architecture**](docs/manual/architecture.md) ·
[**Cheat sheet**](docs/manual/cheat-sheet.md)

## Features

| Feature | What you can do | Try it |
| --- | --- | --- |
| **Deployment from a run** | Name a trained student in a machine YAML to rebuild its program and run it against the sim plant. | [Zero-code deployment](docs/manual/tutorial-deploy.md) |
| **Programs in a pull graph** | Wire nodes by their inputs; one generic environment computes the task's requested outputs. | [Architecture](docs/manual/architecture.md) |
| **Multiple robots** | Define a robot's profile, hand rigs, cameras and workspace once as a cell. | [Add a robot](docs/manual/tutorial-robot.md) |
| **Sensors as nodes** | Use stereo, wrist or fisheye RGB, training-only depth, contact forces and Sharpa tactile images. | [Add a sensor](docs/manual/tutorial-sensor.md) |
| **Tasks from shared parts** | Compose scenes, sensing, fabric actions, success and rewards for lift, reposing and insertion. | [Add a task](docs/manual/tutorial-task.md) |
| **Teacher to student** | Train PPO lift teachers and distill stereo DAgger students from recipes. | [Teacher to student](docs/manual/tutorial-chain.md) |
| **ADEPT** | Pre-train reposing, post-train an FMB insertion teacher and distill a perceptive student. | [ADEPT training](docs/manual/tutorial-adept.md) |
| **FOVI-Dex** | Train a language-conditioned camera policy in one stage, with no teacher, from a foveated camera whose gaze the policy moves. | [FOVI-Dex training](docs/manual/tutorial-fovidex.md) |
| **Curriculum randomization** | Widen physics, actuator, observation and visual randomization as success improves. | [Configuration](docs/manual/configuration.md#randomization-on-a-curriculum) |
| **Validated recipes** | Set YAML values or command-line overrides; unknown keys and unfilled required values stop the launch. | [Configuration](docs/manual/configuration.md) |
| **Physics and rendering choices** | Use PhysX or Newton for KA/RS tasks, with RTX or experimental Newton/OVRTX rendering. | [Change physics and rendering](docs/manual/tutorial-backends.md) |

Start with [Installation](#installation), then run the [smoke test](#smoke-test).
Continue with a [local run](#local-runs) or a [cluster submission](#training-on-an-osmo-cluster),
[play a policy](#playing-a-trained-policy), and [deploy a student](#deployment).

Watch the project recordings:
[Rizon–Sharpa lift in PhysX](docs/assets/media/rizon-physx-v4.mp4) ·
[the same task in Newton](docs/assets/media/rizon-newton.mp4) ·
[the student's left camera](docs/assets/media/rizon-rtx-left.mp4).
They show learned policies in simulation.
[Banner sources](docs/assets/readme/PROVENANCE.txt).

Robots in this release:

- **Kuka-Allegro (KA):** lift, cspace reposing (population-based training, PBT) and FMB insertion.
- **Rizon-Sharpa (RS):** lift, cspace reposing (PBT) and five insertion tasks, with FMB vision and
  visuotactile students, and the clutter lift: a language-conditioned lift from clutter whose
  camera policies (FOVI-Dex's foveated policy among them) train with PPO, without a teacher.
- **Droid FR3** (a Franka FR3 with a Robotiq 2F-85 gripper): lift.

Teachers train with PPO on privileged simulator state. Students distill a teacher with DAgger
from stereo cameras (plus TacMap tactile images for the RS visuotactile student) and deploy
against a simulated plant; the real-robot path is not part of this repository. Contributors start
at [AGENTS.md](AGENTS.md).

## Requirements and access

- **Host:** x86_64 Linux with glibc 2.35 or newer (Ubuntu 22.04 or newer: the Isaac Sim 6.3
  wheels are `manylinux_2_35_x86_64`) and an NVIDIA GPU whose driver meets `nvidia_driver_min`
  in [`deps.toml`](deps.toml), plus
  [uv](https://docs.astral.sh/uv/getting-started/installation/), git and git-lfs. uv fetches
  Python itself.
- **W&B:** runs log to your W&B account's default entity (on OSMO, to the site profile's
  `wandb_entity`); for another, pass `--wandb_entity=<entity>`
  after the launcher's `--` and use that entity in play and deploy references. A local run can
  pass `--no-wandb` instead (it still names a `--wandb_project`).
- **Cluster:** an OSMO account with access to a GPU pool. Jobs run Isaac Lab's public
  [container](#container) image.

## Installation

Choose a local Python environment or Isaac Lab's container image for step 1.
Both routes continue with the same repository install, Newton patch and W&B setup.
The versions below come from [`deps.toml`](deps.toml).

### 1. Isaac Sim and Isaac Lab

After completing either route, keep its venv active for all remaining commands and use
its `python`. Do not use Isaac Lab's `uv run`: it re-syncs Lab's lock over the packages
installed after it.

#### Local environment

Install Isaac Sim 6.3.0.0 and Isaac Lab v3.1.0 in a new directory that will hold
every checkout. Isaac Lab's lock installs its dependencies, PyTorch among them, into the venv:

```bash
mkdir dex_ws && cd dex_ws
uv venv --python 3.12 --seed env_isaaclab
source env_isaaclab/bin/activate
uv pip install "isaacsim[all,extscache]==6.3.0.0" \
    --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match --prerelease=allow
git lfs install
git clone https://github.com/isaac-sim/IsaacLab.git IsaacLab
git -C IsaacLab checkout --detach v3.1.0
(cd IsaacLab && UV_PROJECT_ENVIRONMENT="$VIRTUAL_ENV" uv sync --frozen --inexact --no-dev \
    --extra isaacsim --extra sb3 --extra skrl --extra rl-games --extra rsl-rl \
    --extra ovrtx --extra fovi --extra video)
python -c 'from isaaclab.cli.prebundles import repoint_prebundle_packages; repoint_prebundle_packages()'
```

#### Container

Isaac Lab publishes an image of the same stack, which NGC serves without a login.
It needs Docker and the NVIDIA Container Toolkit:

```bash
docker run --rm -it --gpus all --entrypoint bash \
    nvcr.io/nvidia/isaac-lab:3.1.0@sha256:ebb5720b0da15bd47cc579541c08b05ec37fd7c82a19a91bb5e5ad4114dce478
source /opt/isaaclab-venv/bin/activate
mkdir -p ~/dex_ws && cd ~/dex_ws
```

Isaac Lab is at `$ISAACLAB_PATH` in the image. The container's files go with it when it exits.

### 2. Dex repositories

Clone fabrics-sim, dex-rl and dex side by side, then install them together so
their dependency pins resolve in one command:

```bash
git clone -b release/1.1.0 https://github.com/NVlabs/Fabrics.git fabrics-sim
git clone -b release/1.1.0 https://github.com/NVlabs/DexRL.git dex-rl
git clone -b release/1.1.0 https://github.com/NVlabs/Dex.git dex
cd dex
uv pip install -e ../fabrics-sim -e "../dex-rl[language]" -e ".[dev,foveated]" "setuptools>=64,<80" "wandb>=0.29,<0.30"
```

Dex's `foveated` extra and dex-rl's `language` extra hold the clutter lift's frozen vision and
instruction text encoders. Keep the directory names: dex expects fabrics-sim and dex-rl beside it,
and dex-rl must stay an editable install because it reads its configs from the checkout.

### 3. Newton patch and check

```bash
bash scripts/apply_isaac_patches.sh
python -c "import dextrah"
```

The script patches the venv's Newton 1.9.0 with texture snapshot and update APIs
([`patches/newton_texture_updates.patch`](patches/newton_texture_updates.patch)); run it again
after any install that replaces Newton.

### 4. Isaac Sim EULA and W&B

```bash
export OMNI_KIT_ACCEPT_EULA=YES
wandb login
```

### Optional

- Browser observer for deployment: `uv pip install -e '.[viser]'`.
- dex-scale, to scale runs out (its README covers using it). In the container, use the image's
  Isaac Lab checkout for `../IsaacLab`:

  ```bash
  git clone -b release/1.1.0 https://github.com/NVlabs/DexScale.git ../dex-scale
  bash ../dex-scale/scripts/utils/install_isaaclab_patch.sh --patch-only ../IsaacLab
  uv pip install -e ../dex-scale
  ```

### Assets

Robot models, objects, scenes, textures and the insertion datasets are not in the repository. Each
recipe pins the ones it needs in the public Hugging Face dataset
[`nvidia/dex-assets`](https://huggingface.co/datasets/nvidia/dex-assets), and a run downloads them
into the Hugging Face cache (`$HF_HUB_CACHE`, default `~/.cache/huggingface/hub`) the first time
it needs them. No Hugging Face token is required. Play and deployment use the assets their checkpoint
recorded; see [asset trees](docs/manual/reference-assets.md).

## Training

One launcher, `python -m dextrah.training.launch`, runs a recipe from `configs/train/` on this
machine or submits it to a cluster.

### Smoke test

```bash
python -m dextrah.training.launch --smoke --num_gpus 1 \
  --recipe_yaml configs/train/lift/kuka_allegro_lift_teacher.yaml
```

`--smoke` runs any recipe for 2 iterations at 48 environments with W&B off. Add `--dry-run` to
print the command instead of running it, or a trailing `-- --viz kit` to open a window.

### Local runs

```text
python -m dextrah.training.launch --local --num_gpus <N> \
  --recipe_yaml configs/train/<task>/<recipe>.yaml \
  -- --wandb_project=<project> [--teacher_ckpt=<run reference>]
```

- Everything after `--` goes to the training script and wins over the recipe
  ([how overrides work](docs/manual/reference-recipes.md#how-overrides-work)).
- Every run except `--smoke` names a `--wandb_project`. Students and insertion chains also need
  `--teacher_ckpt`, in a smoke test too.
- `--num_gpus` above 1 runs `torch.distributed`; `num_envs` is per process.
- Output goes to `logs/dex_rl/<experiment>_<timestamp>/`
  ([saved artifacts](docs/manual/reference-training.md#saved-artifacts)).

### Release recipes

| Step | Recipes (`configs/train/`) | Teacher it needs |
|---|---|---|
| Lift teacher (PPO) | `kuka_allegro_lift_teacher`, `rizon_sharpa_lift_teacher`, `droid_lift_teacher` | none |
| Lift stereo student (DAgger) | `kuka_allegro_lift_distill_stereo`, `rizon_sharpa_lift_distill_stereo`, `droid_lift_distill_stereo` | that robot's lift teacher |
| Reposing pretraining (PPO + PBT, cluster only) | `kuka_allegro_reposing_pretrain_pbt`, `rizon_sharpa_reposing_pretrain_pbt` | none |
| Insertion post-training (BC, then PPO, in one job) | `kuka_allegro_insertion_posttrain_fmb`; `rizon_sharpa_insertion_posttrain_{fmb,bookshelf_shoe,lw_test_tube,motor_rotor_insertion,plug_socket}` | that robot's best reposing policy |
| FMB student (DAgger) | `kuka_allegro_insertion_distill_posttrain_fmb_vision`; `rizon_sharpa_insertion_distill_posttrain_fmb_{vision,visuotactile}` | the `-ppo` run of that robot's `insertion_posttrain_fmb` |
| Clutter lift state teacher (PPO) | `rizon_sharpa_clutter_lift_teacher` | none |
| Clutter lift camera policy (PPO, language-conditioned) | `rizon_sharpa_clutter_lift_{foveated,fixed_camera}_ppo` and their touch variants `rizon_sharpa_clutter_lift_tactile_{foveated,fixed_camera}_ppo` | none |

Every Kuka-Allegro and Rizon-Sharpa recipe except the visuotactile student and the clutter lift's
also has a Newton twin, `<recipe>_newton` ([Newton twins](docs/manual/reference-physics.md#newton-twins));
the clutter lift's camera recipes name Newton after `--`, and their touch variants are PhysX only. GPU and memory
requests for each step are in [Cluster runs](docs/manual/reference-cluster.md#gpu-and-memory-requests).

### Run references

`--teacher_ckpt`, `--init_policy_ckpt` and `--resume` take a local `.pth` path or
`wandb:<entity>/<project>/<run id>`, optionally suffixed `#best`, `#best:<group>` or `#latest`
(the default). How a student picks its teacher:
[Distillation teacher selection](docs/manual/reference-recipes.md#distillation-teacher-selection).

## Training on an OSMO cluster

Without `--local` or `--smoke`, the launcher submits to an OSMO cluster. You need
an OSMO account with access to a GPU pool. Push your checkout first: the job runs
the pushed HEAD, and the launcher refuses unpushed commits and uncommitted edits.

### Setup, once

```bash
curl -fsSL <OSMO server URL>/cli/install.sh | bash
osmo login <OSMO server URL>
osmo credential set wandb-auth --type GENERIC --payload-file wandb_pass=<W&B key file>
mkdir -p configs/local
cp configs/osmo/dex.toml configs/local/osmo.toml   # then set pool and wandb_entity in the copy
```

The server URL comes from your cluster's administrators. Git ignores `configs/local/`.

### Submitting

```text
python -m dextrah.training.launch --profile configs/local/osmo.toml \
  --workflow_name <name> --num_gpus <N> --memory <M> \
  --recipe_yaml configs/train/<task>/<recipe>.yaml \
  -- --wandb_project=<project> [--teacher_ckpt=<run reference>]
```

- Always pass `--memory`: the profile's default is below what the release recipes need. Each
  recipe's request is in [GPU and memory requests](docs/manual/reference-cluster.md#gpu-and-memory-requests).
- Add `--dry-run` to print the job without submitting it.
- Several seeds, another pool, PBT populations and retries are covered in
  [Cluster runs](docs/manual/reference-cluster.md).

### Monitoring

```bash
osmo workflow list
osmo workflow query <workflow id>
osmo workflow logs <workflow id> -n 20   # keeps streaming; Ctrl-C stops it
osmo workflow cancel <workflow id>
```

The workflow id is printed at submission and is the run's id in W&B
(`<entity>/<project>/<run id>`).

## From teacher to student

[Teacher to student](docs/manual/tutorial-chain.md) walks through a lift teacher
and its stereo student. [ADEPT training](docs/manual/tutorial-adept.md) follows
Rizon-Sharpa FMB from reposing pretraining through BC/PPO insertion post-training
to vision or visuotactile distillation. Each tutorial explains the stage
handoffs and when to stop training. [FOVI-Dex training](docs/manual/tutorial-fovidex.md) trains
the clutter lift's foveated policy in one stage.

## Playing a trained policy

```bash
python scripts/rl/play.py --wandb_run "name:<entity>/<project>/<run name>" \
    --num_envs 16 --num_episodes 10
```

- `--wandb_run` takes `name:<entity>/<project>/<display-name prefix>` or
  `id:<entity>/<project>/<run id>`; the task, checkpoint, environment arguments, cameras and
  trained ADR level come from the run.
- To play one checkpoint instead, pass `--task <task id> --checkpoint <.pth or run reference>`
  ([Run references](#run-references)); the task and environment overrides are then yours.
- Students render cameras, so keep `--num_envs` small. A trailing `--viz kit` opens a window.
- More: [Evaluation](docs/manual/reference-evaluation.md#evaluation).

## Deployment

Deployment runs a trained student against a simulated robot, the sim plant.
A deploy YAML names the run, either in a local directory or in W&B. The launcher
loads it and starts the sim plant and robot process.

1. Copy the robot's template:

   ```bash
   mkdir -p configs/local
   cp configs/deploy/program_ka_sim.yaml configs/local/deploy.yaml   # RS: program_rs_sim.yaml
   ```

2. In the copy, set `wandb.entity`, `wandb.project` and `wandb.run` (a run id or display name).

3. Check the plan, then run:

   ```bash
   # Resolve the run and print the processes, launching nothing
   python -m dextrah.deployment.launch --config configs/local/deploy.yaml --print-plan --seed 42

   # Sim plant and robot process, with a fixed seed and lockstep pacing
   python -m dextrah.deployment.launch --config configs/local/deploy.yaml \
       --num_episodes 250 --seed 42 --lockstep step
   ```

Only students deploy; teachers, reposing policies and post-training chains do not. Local runs, the
visuotactile and Droid students, cameras and the browser observer are covered in
[DEPLOYMENT.md](src/dextrah/deployment/DEPLOYMENT.md) and
[Zero-code deployment](docs/manual/tutorial-deploy.md).

## Known issues

- **Newton FMB recipes: finite on the captured scenes, full training not rerun.** On Newton
  (`physics: newton_mjwarp`), the FMB insertion twins
  `rizon_sharpa_insertion_posttrain_fmb_newton` and
  `kuka_allegro_insertion_posttrain_fmb_newton` raised a nonfinite reward early in training
  with MuJoCo Warp 3.12.0, whose default `implicitfast` integrator treats gyroscopic forces
  explicitly and can destabilize a fast-spinning free object. The installed Newton 1.9.0
  stack ships MuJoCo Warp 4.1, which contains the upstream fix
  ([mujoco_warp#1548](https://github.com/google-deepmind/mujoco_warp/pull/1548)). Both stages
  stay finite over 4096 worlds for 500 steps with resets and in a bounded training smoke run;
  the full training stages have not been rerun. PhysX recipes are unaffected.

## Documentation

- [The manual](docs/manual/index.md): installation, quickstart, [tutorials](docs/manual/tutorials.md)
  and the reference pages.
- [Recipe reference](docs/manual/reference-recipes.md) and
  [cluster runs](docs/manual/reference-cluster.md): recipes, overrides, chains, PBT, Newton,
  asset trees, cluster runs.
- [Training workflows](docs/manual/reference-training.md) and
  [evaluation](docs/manual/reference-evaluation.md): train and play entry points, run artifacts.
- [docs/program_env_quickstart.md](docs/program_env_quickstart.md): adding a robot or a task.
- [src/dextrah/deployment/DEPLOYMENT.md](src/dextrah/deployment/DEPLOYMENT.md): deployment.
- [src/dextrah/training/pbt/PBT.md](src/dextrah/training/pbt/PBT.md): population-based training.
- [src/dextrah/program/DESIGN.md](src/dextrah/program/DESIGN.md): the program
  environment's design record.

## Contributing

Architecture, rules and test commands are in [AGENTS.md](AGENTS.md), which `CLAUDE.md` imports.

## License

NVIDIA License; see [LICENSE](LICENSE).
