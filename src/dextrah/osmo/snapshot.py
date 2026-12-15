"""The job's code record: python -m dextrah.osmo.snapshot OUT IMAGE WORKSPACE_ROOT

entry.sh writes it once the code is installed: the image, and every git checkout directly under
the workspace root with its origin URL and HEAD commit. JSON, which is YAML; the launcher uploads
it to W&B with the run as workspace-snapshot.yaml.
"""

import json
import subprocess
import sys
from pathlib import Path
from typing import TypedDict


class Checkout(TypedDict):
    url: str
    commit: str


class Snapshot(TypedDict):
    image: str
    repos: dict[str, Checkout]


def _git(checkout: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(checkout), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def snapshot(image: str, root: Path) -> Snapshot:
    repos = {
        path.name: Checkout(
            url=_git(path, "remote", "get-url", "origin"),
            commit=_git(path, "rev-parse", "HEAD"),
        )
        for path in sorted(root.iterdir())
        if (path / ".git").exists()
    }
    return Snapshot(image=image, repos=repos)


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("usage: python -m dextrah.osmo.snapshot OUT IMAGE WORKSPACE_ROOT", file=sys.stderr)
        return 2
    out, image, root = argv
    Path(out).write_text(json.dumps(snapshot(image, Path(root)), indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
