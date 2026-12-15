"""The environment of a child process that must run this checkout's code."""

import os
from pathlib import Path

# From this file's location, not from the imported dextrah, so a test can tell which
# checkout was imported.
REPO_ROOT = Path(__file__).resolve().parents[1]


def checkout_env() -> dict[str, str]:
    """``os.environ`` with this checkout's ``src/`` first on PYTHONPATH.

    The checkout root holds no package (it is under ``src/``), so a child without ``src/`` first
    imports the editable install, which may be another checkout's (a launcher then refuses to
    start). An unset PYTHONPATH adds no empty entry, which would put the child's cwd on its path.
    """
    inherited = os.environ.get("PYTHONPATH")
    entries = [str(REPO_ROOT / "src"), *([inherited] if inherited else [])]
    return {**os.environ, "PYTHONPATH": os.pathsep.join(entries)}
