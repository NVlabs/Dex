# DextrAH-RGB

Maintained recipes derived from **DextrAH-RGB: Visuomotor Policies to Grasp
Anything with Dexterous Hands**, Singh, Allshire, Handa, Ratliff and Van Wyk,
arXiv:2412.01791 (2024).
[Paper](https://arxiv.org/abs/2412.01791),
[project](https://dextrah-rgb.github.io/), [citation](../../CITATION.cff).

## Teacher → stereo student

The privileged Kuka-Allegro lift teacher learns a pose-PCA fabric action with
11 dimensions: six for the palm pose and five hand synergies. Its checkpoint
teaches a stereo RGB and proprioception student through DAgger:

| Stage | Recipe | Task and agent |
|---|---|---|
| PPO teacher | [kuka_allegro_lift_teacher.yaml](../../configs/train/lift/kuka_allegro_lift_teacher.yaml) | `Dextrah-KukaAllegro-Pose-Lift-Program`; `dex_rl_ppo_cfg.yaml` |
| Stereo student | [kuka_allegro_lift_distill_stereo.yaml](../../configs/train/lift/kuka_allegro_lift_distill_stereo.yaml) | `Dextrah-KukaAllegro-Pose-Lift-Distill-Program`; `dex_rl_dagger_cfg.yaml` |

Both tasks and their agents live in [the KA lift folder](../../src/dextrah/envs/kuka_allegro/lift/).
The student requires `teacher_ckpt`; pass the output of the teacher stage,
including its checkpoint metadata sidecar. The recipes pin no teacher run.

Run from the repository root with the [workspace prerequisites](../../README.md#installation):

```bash
python -m dextrah.training.launch --local --num_gpus 1 \
  --recipe_yaml configs/train/lift/kuka_allegro_lift_teacher.yaml \
  -- --wandb_project=<project>

python -m dextrah.training.launch --local --num_gpus 1 \
  --recipe_yaml configs/train/lift/kuka_allegro_lift_distill_stereo.yaml \
  -- --wandb_project=<project> --teacher_ckpt=<teacher-checkpoint>
```

Use a local checkpoint path or `wandb:<entity>/<project>/<run>` reference. Add
`--smoke` for a short validation run. The `_newton` twins run the same two stages
with explicit Newton contact settings; see the [physics reference](../manual/reference-physics.md#newton-reposing-prerequisite).

The task programs use the shared [task library](../../src/dextrah/tasks/),
[Fabric node](../../src/dextrah/nodes/fabric.py) and
[camera rig](../../src/dextrah/nodes/camera_rig.py). The
[lift observation layouts](../../src/dextrah/envs/kuka_allegro/lift/obs_layouts.py)
bind the teacher and student channels; their [agent YAMLs](../../src/dextrah/envs/kuka_allegro/lift/agents/)
own policy architecture and optimization settings.

## What changed since the paper

These recipes use dex-rl and the program environment, with the current ordered
observation layouts, artifact contracts, asset pins and stereo encoder. They
are maintained descendants, not established reproductions of the paper's runs;
the paper's source revision has not been established here. Historical code is
available from the [paper's DEXTRAH repository](https://github.com/NVlabs/DEXTRAH).

The Newton twins are later backend variants.
The later [Rizon-Sharpa teacher](../../configs/train/lift/rizon_sharpa_lift_teacher.yaml) and
[stereo student](../../configs/train/lift/rizon_sharpa_lift_distill_stereo.yaml) follow the two-stage
pattern with that robot's 29-dimensional action; they are not the original
Kuka-Allegro method recipes.
