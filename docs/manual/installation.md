# Installation

Dex installs into one Python environment with Isaac Sim and Isaac Lab, together
with its two Python dependencies from the same family: DexRL (algorithms and
the policy-network framework) and fabrics-sim (the geometric fabric
controller). The `dex_tensors` engine ships inside this repository.

You need an x86_64 Linux host with an NVIDIA GPU, uv, git and git-lfs; the
README's [Requirements and access](../../README.md#requirements-and-access)
lists each one.

## Install

The README's [Installation](../../README.md#installation) is the procedure:
choose a local `uv` environment with Isaac Sim and Isaac Lab v3.1.0, or Isaac Lab's
public container image. Both routes continue with fabrics-sim, DexRL and
Dex from their release branches in one editable install, then this checkout's
Newton patch (`scripts/apply_isaac_patches.sh`), the Isaac Sim
EULA and the W&B login. The local checkout uses the `v3.1.0` tag; its full commit
identity and the container digest are recorded in [`deps.toml`](../../deps.toml).
The local route syncs Isaac Lab's lock into the venv, which installs its dependencies,
PyTorch among them.

Use the activated environment's `python`, not Isaac Lab's `uv run`: that command
re-syncs Lab's lock over packages installed afterwards. The repositories and the
setuptools/W&B pins install together so their requirements resolve together. Kit
extensions need `pkg_resources`, which setuptools 82 removes; W&B minor releases
can remove APIs used by training. The `dev` extra adds pytest and ruff.
DexRL must remain editable because its `dexrl:` includes read the checkout's configs.

The container has its venv at `/opt/isaaclab-venv` and Isaac Lab at
`/workspace/isaaclab` (`$ISAACLAB_PATH`). Its user is unprivileged, with home `/root`.
NGC serves the pinned image without a login. OSMO runs the same image and
`src/dextrah/osmo/entry.sh` installs the repositories and applies the patch at startup.
For workstation use, Docker and the NVIDIA Container Toolkit are required; files in
the disposable container are lost when it exits.

Export `OMNI_KIT_ACCEPT_EULA=YES` before a run or GPU test; otherwise Kit asks on stdin.

The patch script checks the Newton version it was written for before patching,
skips the patch when already applied and refuses an incompatible source. An
install that replaces Newton drops the patch, so run the script again after one.

The pinned Warp already includes the tiled BVH stack fix. The Newton patch
provides public texture snapshot and update APIs while preserving texture
resources and buffer addresses between resets. Changes that require camera-query
recapture are reported to the matching DexScale renderer bridge.
The patch is attributed in `patches/LICENSE-Newton` (Copyright 2026 The Newton
Developers, Apache-2.0).

## Add DexScale

To train Dex tasks on DexScale's elastic host, install DexScale into the same
environment after Dex's patch, applying its stage-reuse patch first (the
README's [Optional](../../README.md#optional) section). In the container, use
the image's Isaac Lab checkout instead of `../IsaacLab`. That patch enables persistent stage reuse; like
Dex's, it skips patches already applied and refuses an incompatible source.
Stage reuse and texture randomization under captured Newton camera rendering
need it too (see
[Rendering prerequisites](reference-physics.md#rendering-prerequisites)). DexScale
does not depend on Dex; Dex supplies the tasks.
[Scale with DexScale](tutorial-dexscale.md) explains what it changes about training.

## Assets

Robot, object and scene assets are Hugging Face dataset trees that each recipe
pins by commit. A cold cache downloads from the public
`nvidia/dex-assets` dataset; no token or access request is needed.
`HF_HUB_CACHE` shares a cache between users and machines, and
`HF_HUB_OFFLINE=1` runs from a complete cached snapshot
([Assets](../../README.md#assets)).

## Check the installation

The first quickstart step checks everything at once, assets included:

```bash
python -m dextrah.training.launch --smoke --num_gpus 1 \
  --recipe_yaml configs/train/lift/kuka_allegro_lift_teacher.yaml
```

The CPU test suite runs without a simulator. Tests marked `asset_trees` fetch
published assets into the cache; deselect them
with `-m "not gpu and not asset_trees"` (fabrics-sim's library trees are still
read):

```bash
PYTHONPATH=src:. python -m pytest tests/ -m "not gpu" -x -q
```

Tests that read published assets declare `@pytest.mark.asset_trees("tree_name", ...)`.
They fetch only those trees from the pins in `tests/asset_trees.yaml`, then bind them
before the test. Unit tests also load fabrics-sim's library trees; mocked entry-point
tests use explicit stand-ins, never substitute assets for real simulator probes.
`pytest tests/ -m "not gpu and not asset_trees" --ignore-glob='*_integration.py'`
excludes the additional published-tree and simulator tests; the library trees are still
required. Run one file or test by its path, for example
`PYTHONPATH=src:. python -m pytest tests/program/test_action_mapping_hand_absolute.py -x -v`.

Continue with the [quickstart](quickstart.md).
