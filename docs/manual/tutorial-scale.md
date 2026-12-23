# Launch on a cluster

You have run a recipe on your machine and played its checkpoint
([Evaluate a checkpoint](tutorial-evaluate.md)); this page takes recipes
beyond your machine.

The recipe that runs on your machine is the recipe that runs on a cluster: the
recipe launcher submits it to an OSMO cluster. The next tutorial,
[Scale with DexScale](tutorial-dexscale.md), runs simulation and learning
apart instead.

## Submit a recipe to OSMO

Without `--local` or `--smoke`, the launcher submits the recipe to OSMO with a
site profile (`--profile`), which names the pool and the
credentials. The job runs Isaac Lab's public image and clones dex and the `deps.toml`
repositories at start, at the commits you pushed:

```bash
python -m dextrah.training.launch --dry-run --profile configs/osmo/dex.toml \
  --workflow_name <name> --num_gpus 4 --memory 480Gi \
  --recipe_yaml configs/train/lift/kuka_allegro_lift_teacher.yaml \
  -- --wandb_project=<project>
```

`--dry-run` prints the job specs without sending them; the same command without
`--dry-run` submits it. It fetches origin, so it needs network access and a
pushed HEAD.

The recipe file ships from your checkout; the code comes from your pushed HEAD,
not from your working tree ([cluster runs](reference-cluster.md)). Workflow
names must start with a letter.

Useful submission options:

- `--pool` names the OSMO pool: the site profile's `pool` unless you pass
  another one your account can use;
- `--seeds N` submits N identical jobs suffixed `-seed_<i>`;
- `--memory`, `--cpu`, `--storage` and `--exec_timeout` size the job;
- `--retries N` restarts a crashed run from its newest complete checkpoint;
- `--pbt` submits one job per policy of a population-based-training recipe
  (`--pbt_root` names its shared directory).

[Cluster runs](reference-cluster.md) documents each one, and the site profile holds
the defaults they override.

Follow a submitted run with the OSMO CLI. `logs` streams until it is
interrupted, so bound it with `timeout`:

```bash
osmo workflow list
osmo workflow query <workflow_id>
timeout 10 osmo workflow logs <workflow_id> -n 20
osmo workflow cancel <workflow_id>
```

## Chain stages in one launch

A recipe with `stages:` runs training runs back to back: for example, the
insertion post-training recipes run a DAgger stage on a reposing teacher, then
a PPO stage the launcher starts from its checkpoint. One launch runs the whole
chain, and `--stage <name>` reruns one stage alone. The
[ADEPT tutorial](tutorial-adept.md#2-post-train-an-fmb-insertion-teacher) runs one.

Next: [Scale with DexScale](tutorial-dexscale.md) hands a recipe stage to
DexScale, which runs simulation and learning as separate processes.
