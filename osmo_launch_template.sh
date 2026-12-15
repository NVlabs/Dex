#!/usr/bin/env bash
# <one-line experiment description>
# Copy to experiments/osmo_launch_<YYYYMMDD_HHMM>.sh and fill in REPLACE_ME fields.
#
# Usage:
#   ./experiments/osmo_launch_<datetime>.sh             # dry-run (default)
#   ./experiments/osmo_launch_<datetime>.sh --submit    # actually submit
#
# The job runs this checkout's pushed HEAD (commit and push first; the recipe ships with the
# job, so its own edits need no push) on Isaac Lab's public image that its deps.toml pins, with
# the deps.toml repos at the commits the submission pins.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# ── Per-experiment fields ──────────────────────────────────────────────────
PROFILE=configs/local/osmo.toml        # copy and configure per README.md, "Training on an OSMO cluster"
POOL=REPLACE_ME                         # an OSMO pool your account can use
RECIPE=REPLACE_ME                       # e.g. configs/train/lift/kuka_allegro_lift_teacher.yaml
WORKFLOW_NAME=REPLACE_ME                # e.g. ka_teacher or d2026-03-03_ka_teacher
WANDB_ENTITY=REPLACE_ME                # your W&B entity
WANDB_PROJECT=REPLACE_ME               # e.g. dex-<username>
SEEDS=1
NUM_GPUS=8
MEMORY=200Gi

# Extra hydra overrides for this experiment (one per line, quoted).
# If overrides grow, consider editing the recipe yaml instead.
EXTRA_OVERRIDES=(
    # "--num_envs=4096"
    # "env.some_param=value"
    # "algo_cfg.optimizer.lr=1e-4"
)

# ── Arg parsing ────────────────────────────────────────────────────────────
DRY_RUN=--dry-run
if [[ "${1:-}" == "--submit" ]]; then
    DRY_RUN=""
fi

# ── Smoke test (optional — run locally before submitting) ──────────────────
# python -m dextrah.training.launch --smoke --num_gpus 1 --recipe_yaml "$RECIPE"

# ── Submit ─────────────────────────────────────────────────────────────────
python -m dextrah.training.launch \
    --profile "$PROFILE" --pool "$POOL" \
    --num_gpus "$NUM_GPUS" --memory "$MEMORY" \
    --workflow_name "$WORKFLOW_NAME" --seeds "$SEEDS" \
    --recipe_yaml "$RECIPE" \
    $DRY_RUN \
    -- --wandb_entity="$WANDB_ENTITY" --wandb_project="$WANDB_PROJECT" \
       ${EXTRA_OVERRIDES[@]+"${EXTRA_OVERRIDES[@]}"}

if [[ -n "$DRY_RUN" ]]; then
    echo ""
    echo "Dry-run only. Re-run with --submit to actually submit."
fi
