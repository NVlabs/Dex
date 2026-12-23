#!/usr/bin/env bash
# Apply the reset-time texture API to the active environment's Newton, checking the Newton version
# it targets.
set -euo pipefail

if [[ $# -ne 0 ]]; then
    echo "Usage: $0 (no arguments: it patches the active environment's Newton)" >&2
    exit 2
fi
: "${VIRTUAL_ENV:?Activate the target environment first}"
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
NEWTON_VERSION=1.9.0

actual_newton=$(python -c 'from importlib.metadata import version; print(version("newton"))')
if [[ "$actual_newton" != "$NEWTON_VERSION" ]]; then
    echo "ERROR: newton version $actual_newton does not match $NEWTON_VERSION" >&2
    exit 1
fi
newton_site=$(python -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("newton").origin).resolve().parent.parent)')

# Ignore any repository surrounding site-packages: these paths start at newton/.
export GIT_CEILING_DIRECTORIES="$(dirname "$newton_site")"
unset GIT_DIR GIT_WORK_TREE
texture_patch="$SCRIPT_DIR/../patches/newton_texture_updates.patch"
if git -C "$newton_site" apply --reverse --check "$texture_patch" 2>/dev/null; then
    echo "$(basename "$texture_patch"): already applied"
elif git -C "$newton_site" apply --check "$texture_patch"; then
    git -C "$newton_site" apply "$texture_patch"
    echo "$(basename "$texture_patch"): applied"
else
    echo "ERROR: $texture_patch does not apply to $newton_site; that patch was not written" >&2
    exit 1
fi
