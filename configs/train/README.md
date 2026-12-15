# Training recipes

One yaml per training configuration, in the env-task folder of its agent yaml (`lift/`,
`insertion/`, `cspace_reposing/`). The launcher renders a recipe into a
`scripts/rl/train.py` command; print it without running anything:

```bash
python -m dextrah.training.launch --local --dry-run --num_gpus 1 \
    --recipe_yaml configs/train/lift/kuka_allegro_lift_teacher.yaml
```

The recipe documentation lives in the dex manual:

- [Recipe reference](../../docs/manual/reference-recipes.md): inventory, schema, overrides,
  program config keys, distillation teacher selection, special cases (PBT, allocator), stage
  chains, adding a recipe.
- [Cluster runs](../../docs/manual/reference-cluster.md): OSMO submission, PBT roots and
  locking, mounts, retries, memory, training a recipe stage on dex-scale.
- [Asset trees](../../docs/manual/reference-assets.md): pinning, fetching and checkpoint lineage.
- [Physics and rendering](../../docs/manual/reference-physics.md): physics selection, Newton
  twins, Kit-free Newton rendering, Newton reposing.
- [Action chunks](../../docs/manual/reference-training.md#action-chunks).

## Newton reposing prerequisite

See [Newton reposing prerequisite](../../docs/manual/reference-physics.md#newton-reposing-prerequisite).
