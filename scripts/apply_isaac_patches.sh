#!/usr/bin/env bash
# Apply Dex's Warp patch to the active environment's Warp, checking the Warp version it targets.
set -euo pipefail

if [[ $# -ne 0 ]]; then
    echo "Usage: $0 (no arguments: it patches the active environment's Warp)" >&2
    exit 2
fi
: "${VIRTUAL_ENV:?Activate the target environment first}"
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
PATCH_DIR="$SCRIPT_DIR/../patches"
WARP_VERSION=1.17.0

actual_warp=$(python -c 'from importlib.metadata import version; print(version("warp-lang"))')
if [[ "$actual_warp" != "$WARP_VERSION" ]]; then
    echo "ERROR: warp-lang version $actual_warp does not match $WARP_VERSION" >&2
    exit 1
fi
warp_site=$(python -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("warp").origin).resolve().parent.parent)')

# Ignore any repository surrounding site-packages: these paths start at warp/.
export GIT_CEILING_DIRECTORIES="$(dirname "$warp_site")"
unset GIT_DIR GIT_WORK_TREE
warp_patch="$PATCH_DIR/warp_tile_bvh_stack.patch"
if git -C "$warp_site" apply --reverse --check "$warp_patch" 2>/dev/null; then
    echo "$(basename "$warp_patch"): already applied"
elif git -C "$warp_site" apply --check "$warp_patch"; then
    # Clear first: a failed clear must leave headers stock so a retry clears again.
    python "$SCRIPT_DIR/clear_warp_cache.py"
    git -C "$warp_site" apply "$warp_patch"
    echo "$(basename "$warp_patch"): applied"
else
    echo "ERROR: $warp_patch does not apply to $warp_site; that patch was not written" >&2
    exit 1
fi
