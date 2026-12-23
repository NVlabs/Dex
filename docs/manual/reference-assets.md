# Asset trees

The release recipes use the public Hugging Face dataset
[`nvidia/dex-assets`](https://huggingface.co/datasets/nvidia/dex-assets).
No token is required. The first run downloads its pinned folders into
`HF_HUB_CACHE` (default `~/.cache/huggingface/hub`). Play and deployment use the
checkpoint's recorded trees and fetch any missing folders. An offline machine
can use a cache copied from one that fetched those exact commits, with
`HF_HUB_OFFLINE=1` once the snapshot is complete.

For authenticated local downloads, optionally set `HF_TOKEN` or put the token
in a file named by `HF_TOKEN_PATH`. Cluster authentication is described in
[Cluster runs](reference-cluster.md#optional-hugging-face-authentication).

A task or agent that reads a published asset tree declares it: the task's
`TaskEntry(..., asset_trees=...)` maps each tree to `TreeUse(robot=...)`, and an
agent yaml lists its own under a top-level `asset_trees:`. A recipe pins one
version of each declared tree under `assets:`, at the job level or per stage; a
stage's map adds to the job's, tree by tree:

```yaml
assets:
  robot: hf://datasets/<org>/<repo>@<40-hex-commit>/robots/<robot>
stages:
  bc:
    assets:
      bc_scene: hf://datasets/<org>/<repo>@<40-hex-commit>/objects/<scene>
```

- A root pins a Hugging Face dataset, full 40-hex commit and folder. A stage restating a job-level root, two
  stages pinning one tree at different roots (a chain reads one version of a
  tree) and a tree that is both pinned and mounted (a mount named after the tree,
  or whose source holds its pinned folder or lies within it) are refused before the
  first stage runs, as is an `asset_tree` key outside `assets:` (a training flag
  or a hydra override).
- The launcher renders `--asset_tree=<tree>=<root>` per stage. Before training
  it fetches each tree into the native Hugging Face cache (`HF_HUB_CACHE`). A flat run or `--stage` that may resume
  (`--resume` or `--resume_own_wandb_run`) leaves the fetch to training, which takes the
  checkpoint's pins; a whole chain is always fetched first, so a later stage's tree
  problem stops it before its first stage trains. On the cluster a job
  that pins a tree or consumes a checkpoint bundle (below) also gets the cache
  variables. Passing `--hf_token` before `--` mounts the registered `hf-token`
  credential with payload key `token`, exposed through `HF_TOKEN_PATH`; public
  trees and bundles need no token. A trailing `--teacher_ckpt` or
  `--init_policy_ckpt` replaces the recipe's, so the overridden bundle is not used.
  Submitting refuses either flag abbreviated or without a value:
  training's argparse expands a unique prefix, so an abbreviated flag would hide
  its bundle from the launcher. Any credential attached to a job must be registered
  with the OSMO account; submission names a missing credential instead of starting
  a job that cannot mount it.
- `--asset_tree=<tree>=<root>` (a tree name starts with a letter or digit; the rest are letters, digits, `_`, `.` or `-`)
  after `--` wins last-wins, like any passthrough flag, before the launcher fetches anything: it replaces the recipe's root in
  every stage that pins the tree. A flat recipe may gain a tree it does not pin;
  in a chain a tree no stage pins is refused (add it to a stage's `assets:`), and
  with `--stage` so is a tree that stage does not pin.
- `train.py` refuses a run whose `--asset_tree` set differs from the trees its
  task and agent declare, before its env cfg is first built (the `env.*` key
  check included), and sets exactly those trees in the run's mapping. Every checkpoint records
  `asset_pins` (`{tree: root}`) and `asset_lineage` (per consumed input: its ref, file name
  and sha256, and that input's own pins and lineage). A resume binds the
  checkpoint's pins; an `--asset_tree` naming another version is refused, naming
  both roots. Replay and every deployment process check the checkpoint's pins
  the same way before building the task. A checkpoint written before asset
  state existed replays and deploys only a task declaring no trees, and resumes
  only a run that also consumes no input: a distillation student or a chain stage
  started from `--teacher_ckpt` or `--init_policy_ckpt` records no identity of
  the bytes it trained on, so it is refused on resume and restarts instead.
- A consumed input (the teacher, only when the algorithm reads one, and the init
  policy) is copied, with the sidecar and run config read beside it (a teacher's
  ADR level and architecture), into a process-private directory, identified by
  one sha256 over the copied files and loaded from there. Every rank must hold
  the same bytes, a resume must find the bytes its run started from, and an
  input pinning a tree the run also pins must pin the same version; its other
  trees are recorded in `asset_lineage` only and never fetched. A resume need
  not name the init policy again (`--stage ppo -- --resume=...`): the restored
  state replaces its warm start, and its lineage entry carries over. A teacher
  is read for the whole run and must be named.
- An input given as a store root (`--teacher_ckpt=hf://datasets/<org>/<repo>@<40-hex-commit>/teachers/<name>`)
  is a checkpoint bundle: a tree holding one run directory's files,
  `nn/<name>.pth` with its `_meta.pkl` sidecar and `configs/dex_rl_exp.yaml`. It is
  fetched at its pinned commit like any tree but never bound, and its lineage entry adds
  the bundle's root; the bundle is never a pin of the run.

Upload with `hf upload` or `huggingface_hub.upload_folder`, then pin the returned full commit
and folder. Never rewrite either dataset's history: old checkpoints continue to read their
recorded commits. Version folders and a separate asset publisher are unnecessary; Hugging
Face stores the history. Old HF checkpoint entries `{root, manifest_sha256}`
are read by their immutable root, including historical version folders. Old Swift/S3 roots
are refused with recovery guidance. A checkpoint's fabrics-sim trees must match the installed
robot table; otherwise resume on a checkout of its training commit. Recipe trees retain the
checkpoint's recorded roots.
