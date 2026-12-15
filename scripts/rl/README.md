# dex_rl workflows

`train.py` trains a dex-rl policy on a dex task; recipes launch it through
`python -m dextrah.training.launch` ([`configs/train/`](../../configs/train/README.md)).
`play.py` replays a trained run, reading the task, checkpoint and training settings from it:

```bash
python scripts/rl/play.py --wandb_run "name:<entity>/<project>/<run name>" \
    --num_envs 4 --num_episodes 10
```

The workflow documentation lives in the dex manual:

- [Training workflows](../../docs/manual/reference-training.md): single and multi-GPU runs,
  resume, action chunks, buffer and batch sizes, vision DAgger, periodic evaluation, smoke
  test, saved artifacts, common overrides, posttraining from a reposing teacher.
- [Evaluation and replay](../../docs/manual/reference-evaluation.md): `play.py`, Newton
  playback, robot deployment, architecture notes.
