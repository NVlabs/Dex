# Warp patch

With the target Python environment active, run from the dex checkout:

```bash
bash scripts/apply_isaac_patches.sh
```

The script takes no arguments: it patches the active environment's Warp. It
checks the installed `warp-lang` version against its recorded target before
writing. It applies the patch with `git apply --reverse --check` (skip when
already applied), `git apply --check`, then `git apply`. A failed check leaves
the patched files unchanged. Repeating the command finishes an interrupted
install and leaves already patched files untouched.

| Patch | Purpose and source | Licence |
| --- | --- | --- |
| `warp_tile_bvh_stack.patch` | Prevent shared BVH query-stack overflow; [upstream #2182](https://github.com/NVIDIA/warp/pull/2182), with two comment-only context lines adapted | [Warp Apache-2.0](LICENSE-Warp) |

Warp's compiled-kernel cache does not key on these native headers. Before applying
its patch, the script clears the current user's Warp cache, including the
immediate subcaches fabrics-sim creates. Stop processes using that Warp install
first. Cache links and deletion failures refuse the patch; a repeat after a
successful apply does not clear newly compiled kernels. Other users' caches and
existing containers need separate refreshes.

Isaac Lab v3.0.0, the recorded commit, carries the rigid-object stream syncs and
the Fabric capture refresh ([#8339](https://github.com/isaac-sim/IsaacLab/pull/8339))
that dex patched into earlier pins, and no longer has the `rename_builder_labels`
dex rewrote ([#8045](https://github.com/isaac-sim/IsaacLab/pull/8045)), so dex
patches no Lab file.

A host environment set up at the previous Lab pin, 1e520e9d, still holds dex's
former patches to files the new pin changes, so Git refuses the pin move and
the installation stops. Once, before rerunning the installation, check with
`git -C ../IsaacLab status` (the README's layout) that every modified file comes from a
setup patch: dex's former ones (`rigid_object.py`, `physx_manager.py`,
`newton_clone_utils.py`) and, if installed, DexScale's stage-reuse patch, which
its installation step reapplies. Then discard them with
`git -C ../IsaacLab checkout -- .`. That restores tracked files
only, and the stage-reuse patch also adds three files, which `git status` lists
as untracked. If it was installed, delete those too:

```bash
git -C ../IsaacLab clean -f -- \
  source/isaaclab_newton/isaaclab_newton/assets/articulation/graph_buffers.py \
  source/isaaclab_newton/isaaclab_newton/physics/environment_defaults.py \
  source/isaaclab_physx/isaaclab_physx/physics/environment_defaults.py
```

Then rerun the README's installation from step 1, which also moves Isaac Sim to this release's
version. Fresh containers and environments are unaffected.

The same command runs when an OSMO job starts (`src/dextrah/osmo/entry.sh`). Dex's patch
runs before dex-scale's separately owned stage-reuse patch; the add-on installation
is in [Installation](../docs/manual/installation.md#add-dexscale). Isaac Lab's public image ships
stock Isaac Lab and Warp until these install steps run (README.md,
[Container](../README.md#container)).

When moving the dependency pins, update the script's recorded target and retire
or adapt the corresponding patches together. Restore patched dependency files
before checking out a new Lab commit. The stock fixtures under
`tests/fixtures/isaac_patches/` are Warp's two native headers; they retain upstream
copyright headers and use the licence above. Their directory name records the
source version; CPU tests exercise application, refusal and repeat behavior.
