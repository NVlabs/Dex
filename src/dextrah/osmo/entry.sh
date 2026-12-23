#!/bin/bash
# What an OSMO job runs (dextrah.osmo renders and submits it), on Isaac Lab's public image
# (deps.toml `image`): it clones dex at the submitted commit into the workspace root and the
# deps.toml repos beside it at the commits the submission pinned, installs them into the image's
# venv as the README's container steps do, applies the Newton patch, writes the workspace snapshot,
# links the mounts and the output, then runs the command from the workspace root. Run artifacts
# go to W&B from the training entrypoints; the job uploads nothing else unless the submission
# declared an output.
set -euo pipefail

die() {
    echo "ERROR: $*" >&2
    exit 1
}

# The git token the profile's optional git credential delivers arrives as GIT_TOKEN. It goes straight
# into a private credential store (DEX_GIT_STORE) and the script re-executes itself without the
# variable, so no process ever carries it in its environment. The store is deleted once the
# repos are cloned, before any repo's own install code runs.
if [[ -n "${GIT_TOKEN:-}" ]]; then
    [[ -n "${DEX_GIT_HOST:-}" ]] || die "GIT_TOKEN without DEX_GIT_HOST: the workflow was not rendered by dextrah.osmo"
    store="$(mktemp)"
    printf 'https://oauth2:%s@%s\n' "$GIT_TOKEN" "$DEX_GIT_HOST" > "$store"
    exec env -u GIT_TOKEN DEX_GIT_STORE="$store" bash "$0" "$@"
fi
# The job's `git config --global` writes (the credential helper) go to a file of
# its own, not to ~/.gitconfig: a home that outlives the job would keep a helper naming a deleted
# store.
GIT_CONFIG_GLOBAL="$(mktemp)"
export GIT_CONFIG_GLOBAL
trap 'rm -f "${DEX_GIT_STORE:-}" "$GIT_CONFIG_GLOBAL"' EXIT

for var in COMMAND_B64 COMMAND_SHOWN_B64 DEX_WORKSPACE_ROOT DEX_INPUT_ROOT DEX_REPO_URL \
    DEX_COMMIT DEX_IMAGE; do
    [[ -n "${!var:-}" ]] || die "$var unset: the workflow was not rendered by dextrah.osmo"
done
# Empty when deps.toml lists no repos, but always set.
[[ -v DEX_REPO_REFS ]] || die "DEX_REPO_REFS unset: the workflow was not rendered by dextrah.osmo"
[[ -n "${VIRTUAL_ENV:-}" ]] \
    || die "VIRTUAL_ENV unset: the job expects Isaac Lab's image (deps.toml image)"
# The image's venv, which its shell does not activate: every python3 and uv below is the venv's.
# shellcheck disable=SC1091
source "$VIRTUAL_ENV/bin/activate"

# With an output, the spec passes OSMO's output staging directory as the argument.
output_dir="${1:-}"
COMMAND=$(printf '%s' "$COMMAND_B64" | base64 -d)

echo "============================================"
echo "OSMO job"
echo "============================================"
echo "  Workflow:  ${OSMO_WORKFLOW_NAME:-unknown}"
echo "  ID:        ${OSMO_WORKFLOW_ID:-unknown}"
# As the submitter printed it (credential-bearing VAR=value prefixes masked, the base64 recipe
# shortened).
echo "  Command:   $(printf '%s' "$COMMAND_SHOWN_B64" | base64 -d)"
echo "============================================"
echo ""

workspace_root="$DEX_WORKSPACE_ROOT"
checkout="$workspace_root/dex"

# The code. This runs before the mounts: a mount links into a repo directory, and a parent
# created for it would keep that repo from cloning.
echo "=== Code ==="
mkdir -p "$workspace_root"
[[ -z "$(ls -A "$workspace_root")" ]] || die "$workspace_root is not empty: the job expects the public image, which carries no repos"
# git never waits for a prompt, and the token never travels in a URL: the credential store
# answers plain https.
export GIT_TERMINAL_PROMPT=0
if [[ -n "${DEX_GIT_STORE:-}" ]]; then
    git config --global credential.helper "store --file $DEX_GIT_STORE"
fi
# The image has no git-lfs: the repos keep only docs media in LFS, which a job does not read, so
# those stay pointer files.
# fetch: the one commit, which a branch moved after the submission does not lose while it exists.
clone_at() {
    local dir="$1" url="$2" commit="$3"
    git init -q "$dir"
    git -C "$dir" remote add origin "$url"
    git -C "$dir" fetch -q --depth 1 origin "$commit"
    git -C "$dir" checkout -q --detach FETCH_HEAD
}
echo "  dex: $DEX_REPO_URL @ ${DEX_COMMIT:0:10}"
clone_at "$checkout" "$DEX_REPO_URL" "$DEX_COMMIT"
# deps.toml as shell variables (DRIVER_MIN, PINS, REPO_NAMES, REPO_URLS, REPO_EXTRAS), read with
# the image's Python before dextrah is installed. Assigned first: a failing read stops the job
# here, where an eval of its empty output would not.
assignments="$(env -u WANDB_API_KEY python3 -I "$checkout/src/dextrah/deps.py" shell "$checkout/deps.toml")"
eval "$assignments"
# DEX_REPO_REFS: `name=commit` for every deps.toml repo, on one line, read as words (no glob
# expansion); a line break would end the read early, dropping pins.
[[ "$DEX_REPO_REFS" != *$'\n'* ]] || die "DEX_REPO_REFS must be one line of name=commit words"
declare -A pinned=()
read -ra pairs <<< "$DEX_REPO_REFS"
for pair in ${pairs[@]+"${pairs[@]}"}; do
    name="${pair%%=*}"
    [[ " ${REPO_NAMES[*]} " == *" $name "* && "${pair#*=}" =~ ^[0-9a-f]{40}$ ]] \
        || die "DEX_REPO_REFS: $pair is not name=<full commit> for a deps.toml repo (${REPO_NAMES[*]})"
    [[ -z "${pinned[$name]:-}" ]] || die "DEX_REPO_REFS pins $name twice"
    pinned[$name]="${pair#*=}"
done
installs=()
for i in "${!REPO_NAMES[@]}"; do
    name="${REPO_NAMES[$i]}"
    [[ -n "${pinned[$name]:-}" ]] || die "DEX_REPO_REFS has no commit for deps.toml repo $name"
    echo "  $name: ${REPO_URLS[$i]} @ ${pinned[$name]:0:10}"
    clone_at "$workspace_root/$name" "${REPO_URLS[$i]}" "${pinned[$name]}"
    extras="${REPO_EXTRAS[$i]}"
    installs+=(-e "$workspace_root/$name${extras:+[$extras]}")
done
# The clones are complete: nothing after this reaches the git host with the job's token. The
# helper goes too, since the store helper saves any credential a later https fetch succeeds with,
# which would put the file back.
if [[ -n "${DEX_GIT_STORE:-}" ]]; then
    rm -f "$DEX_GIT_STORE"
    git config --global --unset credential.helper
fi

# The GPUs this job runs on need the driver the image's CUDA runtime requires. A job without
# GPUs has no nvidia-smi and nothing to check; Isaac Sim refuses to start there.
if command -v nvidia-smi >/dev/null; then
    drivers="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader)" \
        || die "nvidia-smi is installed but cannot query the GPUs"
    for driver in $drivers; do
        lowest="$(printf '%s\n%s\n' "$driver" "$DRIVER_MIN" | sort -V | head -n1)"
        [[ "$lowest" == "$DRIVER_MIN" ]] || die "NVIDIA driver $driver is older than $DRIVER_MIN, which this Isaac Sim needs"
    done
fi

# The README's container install, in one resolve so the pins hold with the repositories, then
# the Newton patch. The installs run the repos' build code: they run without the W&B key.
echo "=== Install ==="
env -u WANDB_API_KEY uv pip install "${installs[@]}" -e "$checkout[dev,foveated]" "${PINS[@]}"
env -u WANDB_API_KEY python3 -c "import dextrah"
env -u WANDB_API_KEY bash "$checkout/scripts/apply_isaac_patches.sh"

# The run's code record, which the launcher uploads to W&B: the image and every checkout's
# commit. python3 is the image's venv, where the install put dextrah.
python3 -m dextrah.osmo.snapshot "$workspace_root/workspace-snapshot.yaml" "$DEX_IMAGE" "$workspace_root"
echo ""

# Link TARGET at PATH, a mount's or the output's destination; a relative PATH is under the
# workspace root. A path in the workspace stays there (a symlink in a cloned repo may not carry it
# elsewhere), and a path that exists is a cloned repo's file, which the link would hide.
link_at() {
    local label="$1" path="$2" target="$3" parent root
    [[ "$path" == /* ]] || path="$workspace_root/$path"
    if [[ "$path" == "$workspace_root"/* ]]; then
        parent="$(realpath -m "$(dirname "$path")")"
        root="$(realpath "$workspace_root")"
        [[ "$parent" == "$root" || "$parent" == "$root"/* ]] \
            || die "$path leads to $parent, outside $workspace_root, through a symlink in a cloned repo"
    fi
    if [[ -e "$path" || -L "$path" ]]; then
        die "$path already exists in a cloned repo; choose another destination, or untrack it"
    fi
    mkdir -p "$(dirname "$path")"
    ln -s "$target" "$path"
    echo "  $label at $path"
}

# Link each mount onto its destination. OSMO stages the Nth input at /osmo/data/input/N as a
# directory holding every object under the URL (an empty one when the URL matches nothing, a
# one-file directory when it names a single object). A mount that staged nothing is fatal here
# rather than minutes into simulator startup.
if [[ -n "${MOUNTS_B64:-}" ]]; then
    mapfile -t mounts < <(printf '%s' "$MOUNTS_B64" | base64 -d)
    for index in "${!mounts[@]}"; do
        # The submitter checked URL:PATH; PATH is colon-free, so the last colon separates.
        url="${mounts[$index]%:*}"
        staged="$DEX_INPUT_ROOT/$index"
        if [[ ! -d "$staged" || -z "$(ls -A "$staged")" ]]; then
            die "mount '$url' staged nothing at $staged: no objects under that URL"
        fi
        # A trailing '/' mounts a prefix as a directory; otherwise the URL names one object,
        # and its file is linked, not its wrapper directory.
        if [[ "$url" != */ ]]; then
            staged="$staged/$(basename "$url")"
            [[ -f "$staged" ]] || die "mount '$url' names a single object but $staged is not a file; end the URL with '/' to mount a prefix"
        fi
        link_at "Mounted $url" "${mounts[$index]##*:}" "$staged"
    done
    echo ""
fi

# Link the output destination onto OSMO's output directory, which OSMO uploads when the task
# completes, and not when it fails: the command owns the job's exit status.
if [[ -n "${OUTPUTS_B64:-}" ]]; then
    output=$(printf '%s' "$OUTPUTS_B64" | base64 -d)
    url="${output%:*}"
    if [[ "$output_dir" != /* || ! -d "$output_dir" ]]; then
        die "output '$url' declared but OSMO provided no output directory (got '$output_dir')"
    fi
    link_at "Output $url" "${output##*:}" "$output_dir"
    echo ""
fi

# The status is captured, not left to set -e, to log it before exiting with it.
echo "=== Command ==="
cd "$workspace_root"
set +e
# Shell text the submitter wrote (workflow.command_line): every token quoted, and leading
# VAR=value tokens left bare so they stay assignments, which "$@" would run as a command name.
# eval is safe on that text alone: a bare name matches only [A-Za-z_][A-Za-z0-9_]*, and every
# value and argument is shlex-quoted (tests/osmo/test_workflow.py pins both).
eval "$COMMAND"
command_rc=$?
set -e
echo ""
echo "Command exited with code $command_rc"
exit $command_rc
