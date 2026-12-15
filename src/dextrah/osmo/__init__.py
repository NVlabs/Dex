"""Submit commands to OSMO: Isaac Lab's public image, this checkout cloned into it at start.

A job runs on deps.toml's `image`, Isaac Lab's public image of this checkout's Isaac Sim stack.
Its `entry.sh` clones this repository at the submitted commit into `/root/dex_ws/dex` and the
deps.toml repositories beside it at the commits the submission pinned, installs them into the
image's venv, applies `scripts/apply_isaac_patches.sh`, links the mounts and the output, then runs
the command from `/root/dex_ws`.

- `profile.py`: the site profile, every value the submitter cannot know about a cluster.
- `workflow.py`: mounts, outputs and delivered files, and the workflow spec of one job.
- `submit.py`: the checks on the checkout, the pinned refs, and the submission.
- `entry.sh`: what the job runs.
- `python -m dextrah.osmo`: one command; `dextrah.training.launch` submits recipes through it.
"""


class SubmitError(Exception):
    """A submission input is invalid, or the checkout cannot be submitted as it is."""
