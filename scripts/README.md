# Scripts

Index of the standalone tools in this directory. Training itself is not here:
recipes live in `configs/train/` and run through
`python -m dextrah.training.launch` — see the
[recipe reference](../docs/manual/reference-recipes.md) for the schema, override semantics and
`--smoke` for a fast sanity run, and [cluster runs](../docs/manual/reference-cluster.md) for
cluster invocations.

## rl/

`train.py` and `play.py`, this repo's training and playback entry points, which
wrap dex-rl. The
launcher runs `train.py` for every recipe; `play.py` plays a run's checkpoint
with its task, env args and trained ADR level resolved from W&B or the local
cache. See [training workflows](../docs/manual/reference-training.md) and
[evaluation and replay](../docs/manual/reference-evaluation.md).
