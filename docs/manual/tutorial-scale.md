# Launch at scale

The recipe that runs on your machine is the recipe that runs on a cluster. Dex
supports two ways to scale a run: submitting it to an OSMO cluster through the
recipe launcher, and handing a recipe stage to DexScale's training host.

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
chain, and `--stage <name>` reruns one stage alone. [Teacher to
student](tutorial-chain.md) uses them.

## Train a recipe stage on DexScale

[`dextrah.training.stage_source`](../../src/dextrah/training/stage_source.py)
resolves one recipe stage for another training host without launching it. The
host names the recipe, the stage and its checkpoint inputs; the recipe is not
copied and gains no host keys:

```python
from dextrah.training.stage_source import resolve_stage

source = resolve_stage(
    "configs/train/lift/kuka_allegro_lift_distill_stereo.yaml",
    None,
    inputs={"teacher_ckpt": "/abs/path/to/teacher.pth"},
)
```

Resolution uses the launcher's own merge rules and training parser, and the
host keeps run identity, process placement and mounts. DexScale's own
documentation covers running Dex tasks on its elastic training host.

## Retained-stage reconstruction

Reuse requires the same environment count and spacing; a changed grid is rejected before
replication. Use a fresh simulation to change the layout.

With the optional Isaac Lab stage-reuse patch, environment reconstruction inside
`SimulationContext.reuse_stage()` keeps the simulation's existing clone plan and
uses native replication's reuse path. Fresh environment wrappers and task graphs
are still constructed. Ordinary standalone construction does not require the patch.
Changing physical assets requires a patch version exposing
`SimulationContext.reuse_stage(scene_edit=callback)`: the callback authors replacement
USD prims before environment reconstruction. This boundary supports headless PhysX
only. A patch without that argument requires a fresh simulation for asset changes;
simply changing an asset config does not replace retained USD prims.
