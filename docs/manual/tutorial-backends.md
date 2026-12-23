# Change physics and rendering

You have trained, played and deployed a shipped recipe. The tutorials from here
make it your own, starting with the simulator under it.

A Kuka-Allegro or Rizon-Sharpa task does not name its simulator. Physics and
rendering are selectors on the command line, so the same task trains on PhysX
or Newton physics and renders its cameras with Isaac Sim RTX or Newton's
renderer. Scene setup that depends on
the backend reads the resolved physics configuration; nothing is inferred from
the task name.

## Select physics

`physics=physx` is the default. `physics=newton_mjwarp` selects Newton with the
MuJoCo Warp solver, the one Newton solver Dex qualifies. The Newton twins of
the shipped recipes (`*_newton.yaml`) state the selector themselves:

```bash
python -m dextrah.training.launch --smoke --num_gpus 1 \
  --recipe_yaml configs/train/lift/rizon_sharpa_lift_teacher_newton.yaml
```

To move another recipe to Newton, pass the selector after `--`. Newton's narrow
phase also needs its triangle-pair capacity for the scene and environment
count; an undersized capacity stops the run and names the count it measured:

```bash
python -m dextrah.training.launch --local --num_gpus 1 \
  --recipe_yaml configs/train/lift/kuka_allegro_lift_teacher.yaml \
  -- physics=newton_mjwarp env.sim.physics.collision_cfg.max_triangle_pairs=<capacity> \
     --wandb_project=<project>
```

## Select rendering

Camera-based students render with `renderer=isaacsim_rtx`, `renderer=ovrtx` or
`renderer=newton_renderer`, chosen independently of physics. Isaac RTX is the
measured renderer, with calibrated intrinsics and the full visual
randomization; OVRTX and the Newton renderer are experimental, and wrist
cameras still require RTX:

```bash
python -m dextrah.training.launch --local --num_gpus 1 \
  --recipe_yaml configs/train/lift/rizon_sharpa_lift_distill_stereo_newton.yaml \
  -- renderer=ovrtx --teacher_ckpt=<teacher-checkpoint> --wandb_project=<project>
```

Training records the selectors it ran with. Playback and `--resume` restore
them, and selectors on a later command line take precedence.

## Watch a Newton run

`play.py` plays Newton runs with the same entry point. With a display, Newton's
own viewer opens with `--viz newton_gl`:

```bash
python scripts/rl/play.py --wandb_run "name:<entity>/<project>/<run name>" \
  --num_envs 9 --num_episodes 0 --max_steps 0 --viz newton_gl
```

## Know the limits

- The Newton recipes need a Newton build with a verified fix for
  [Newton #4526](https://github.com/newton-physics/newton/issues/4526), which
  can produce wrong contact normals; qualify the selected dependency before
  training, as the
  [prerequisite](reference-physics.md#newton-reposing-prerequisite)
  describes.
- The Newton insertion recipes on the FMB objects stopped on a nonfinite
  reward with MuJoCo Warp 3.12.0; the shipped MuJoCo Warp carries the fix,
  but their full training stages have not been rerun. The
  [known issue](../../README.md#known-issues) has the details.

[Physics and rendering](reference-physics.md#physics-selection-for-kuka-and-rizon)
holds the full selection rules.

Next: [Add a task](tutorial-task.md) assembles a task of your own from the
shipped parts.
