# Teacher to student

You can run, play and scale one recipe ([Run a shipped recipe](tutorial-recipe.md)
to [Scale with DexScale](tutorial-dexscale.md)); this page chains two. If you
submitted the Kuka-Allegro lift teacher in [Launch on a cluster](tutorial-scale.md),
that run can be the teacher in step 2.

Dex trains dexterous skills in stages. A teacher learns with PPO from
privileged simulator state; a student learns from cameras by imitating it with
DAgger. Each stage is a recipe in `configs/train/`, and each hands the next
one its checkpoint. For reposing pretraining, FMB post-training and perceptive
distillation, follow [ADEPT: pre-train, post-train, distill](tutorial-adept.md).

## 1. Train a lift teacher

```bash
python -m dextrah.training.launch --local --num_gpus 4 \
  --recipe_yaml configs/train/lift/kuka_allegro_lift_teacher.yaml \
  -- --wandb_project=<project>
```

## 2. Distill a stereo student

The student recipe needs `--teacher_ckpt`: a local `.pth` path or
`wandb:<entity>/<project>/<run id>`, optionally suffixed `#best`,
`#best:<group>` or `#latest` (the default). A smoke run of the student checks
the whole hand-off on one GPU:

```bash
python -m dextrah.training.launch --smoke --num_gpus 1 \
  --recipe_yaml configs/train/lift/kuka_allegro_lift_distill_stereo.yaml \
  -- --teacher_ckpt=<teacher-run-or-checkpoint>
```

```bash
python -m dextrah.training.launch --local --num_gpus 4 \
  --recipe_yaml configs/train/lift/kuka_allegro_lift_distill_stereo.yaml \
  -- --wandb_project=<project> --teacher_ckpt=<teacher-run>
```

The student renders stereo cameras, imitates the teacher's actions and trains at
the teacher's recorded ADR level. Its recipe runs 192 environments, because the
cameras take GPU memory, and its agent YAML's `embedding.augmentation` block
applies color jitter, motion blur and random background replacement to the images; how the teacher checkpoint is chosen is in
[distillation teacher selection](reference-recipes.md#distillation-teacher-selection).
The student declares a deployment plan, so it is ready for
[deployment](tutorial-deploy.md) as soon as it has a checkpoint.

<a id="3-pretrain-then-post-train"></a>

The pretraining and post-training walkthrough is in the
[ADEPT tutorial](tutorial-adept.md).

## The Rizon-Sharpa chain

The lift steps have Rizon-Sharpa recipes: `rizon_sharpa_lift_teacher` and
`rizon_sharpa_lift_distill_stereo`. The
[recipe inventory](reference-recipes.md#recipe-inventory) lists the recipes,
and [cluster runs](reference-cluster.md) their GPU and memory sizing.

## Cluster training schedule

Each step is the [submission command](../../README.md#submitting) with the recipe named and its `--num_gpus` and `--memory`
from [GPU and memory requests](reference-cluster.md#gpu-and-memory-requests); the arguments shown go after `--`, beside
`--wandb_project=<project>`. Take run ids as in [run naming](reference-cluster.md#run-names). W&B logs
success on the training rollouts as `Info/in_success_region` and the ADR level as
`Info/adr_num_increments` (50 at the top of every release task's range). The lift agents have
no periodic deterministic evaluation block. Leave each
`--teacher_ckpt` on its default `#latest`, taken once its run is at the top of its ADR range: a
student pins its ADR to that checkpoint's level. A teacher keeps one best checkpoint per ADR
level, `best_adr<level>_*`, ranked by smoothed `Info/in_success_region` within that level:
`#best:adr<level>` takes that level's (another level's if it has none, the latest if the run has
no best checkpoint), and a bare `#best` takes any one of them.

1. **Lift teacher:** `kuka_allegro_lift_teacher`. Its 30000 updates take roughly two days and
   the workflow completes. Go on when its ADR level has reached the top and its success is well
   above zero (an RS lift teacher sometimes only parks its hand at the object and stays at ADR 0:
   train another seed).
2. **Lift student:** `kuka_allegro_lift_distill_stereo`, with
   `--teacher_ckpt=wandb:<entity>/<project>/<teacher run id>`. Its 30000 updates take five to
   seven hours and the workflow completes.

Next: [Zero-code deployment](tutorial-deploy.md) runs the student in the sim
plant.
