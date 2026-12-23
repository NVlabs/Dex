"""Read deps.toml (repository root): what dextrah runs on beyond this repository.

An OSMO job (src/dextrah/osmo/entry.sh) runs this file by path, before dextrah is installed, to
turn deps.toml into shell variables:

    python -I src/dextrah/deps.py shell deps.toml

So it imports the standard library only, never `dextrah`. It lives in the package rather than
beside the script so Python code (the tests, the OSMO submitter) reads deps.toml through the
same checks with `from dextrah import deps`, which also runs `src/dextrah/__init__.py`.
"""

import re
import shlex
import sys
import tomllib
from pathlib import Path
from typing import Any, TypedDict, cast

COMMIT = re.compile(r"[0-9a-f]{40}")
KEYS = ("python", "nvidia_driver_min", "pins", "image", "isaacsim", "isaaclab", "repos")
# An image pulled by digest: `registry/repository:tag@sha256:<digest>`. The digest is what a node
# pulls; the tag says which release it is.
_IMAGE = re.compile(r"[a-z0-9][a-z0-9.:/_-]*:[A-Za-z0-9_.-]+@sha256:[0-9a-f]{64}")
# A repo name is a directory beside the checkout; its leading letter or digit also rules out
# `.` and `..`.
_REPO_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
# PEP 508's distribution name.
_DIST_NAME = re.compile(r"[A-Za-z0-9]([A-Za-z0-9._-]*[A-Za-z0-9])?")
# PEP 685's normalized extra name.
_EXTRA = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")


class IsaacSim(TypedDict):
    requirement: str
    index: str


class IsaacLab(TypedDict):
    url: str
    tag: str
    commit: str
    extras: list[str]


class Repo(TypedDict):
    name: str
    url: str
    ref: str
    extras: list[str]


class Deps(TypedDict):
    python: str
    nvidia_driver_min: str
    pins: list[str]
    image: str
    isaacsim: IsaacSim
    isaaclab: IsaacLab
    repos: list[Repo]


class DepsError(ValueError):
    """deps.toml is missing a key or holds a malformed value."""


def _need(table: dict[str, Any], key: str, where: str) -> Any:
    if key not in table:
        raise DepsError(f"deps.toml has no {where}{key}")
    return table[key]


def _string(table: dict[str, Any], key: str, where: str) -> str:
    value = _need(table, key, where)
    if not isinstance(value, str) or not value:
        raise DepsError(f"deps.toml {where}{key} must be a non-empty string, got {value!r}")
    return value


def _strings(table: dict[str, Any], key: str, where: str) -> list[str]:
    value = _need(table, key, where)
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        raise DepsError(
            f"deps.toml {where}{key} must be a list of non-empty strings, got {value!r}"
        )
    return value


def _table(table: dict[str, Any], key: str, where: str) -> dict[str, Any]:
    value = _need(table, key, where)
    if not isinstance(value, dict):
        raise DepsError(f"deps.toml {where}{key} must be a table, got {value!r}")
    return value


def load(path: Path) -> Deps:
    """deps.toml, with every key checked present, of its type and well-formed."""
    with open(path, "rb") as f:
        return loads(f.read().decode())


def loads(text: str) -> Deps:
    """deps.toml's text (as a commit holds it), checked as load() checks the file."""
    data = tomllib.loads(text)
    unknown = sorted(set(data) - set(KEYS))
    if unknown:
        raise DepsError(f"deps.toml has keys {unknown} that deps.py does not know: {KEYS}")
    python = _string(data, "python", "")
    if not re.fullmatch(r"3\.[0-9]+", python):
        raise DepsError(f"deps.toml python must be a major.minor version, got {python!r}")
    _string(data, "nvidia_driver_min", "")
    pins = _strings(data, "pins", "")
    image = _string(data, "image", "")
    if not _IMAGE.fullmatch(image):
        raise DepsError(
            f"deps.toml image must be repository:tag@sha256:<64 hex digits>, got {image!r}"
        )
    sim = _table(data, "isaacsim", "")
    requirement = _string(sim, "requirement", "isaacsim.")
    index = _string(sim, "index", "isaacsim.")
    lab = _table(data, "isaaclab", "")
    lab_url = _string(lab, "url", "isaaclab.")
    tag = _string(lab, "tag", "isaaclab.")
    extras = _strings(lab, "extras", "isaaclab.")
    commit = _string(lab, "commit", "isaaclab.")
    if not COMMIT.fullmatch(commit):
        raise DepsError(f"deps.toml isaaclab.commit must be a full commit hash, got {commit!r}")
    repos = _need(data, "repos", "")
    if not isinstance(repos, list) or not all(isinstance(r, dict) for r in repos):
        raise DepsError(f"deps.toml repos must be a list of [[repos]] tables, got {repos!r}")
    names, urls, refs = [], [], []
    for repo in repos:
        name = _string(repo, "name", "repos[].")
        # The name becomes a directory: it may not climb out of the deps directory.
        if not _REPO_NAME.fullmatch(name):
            raise DepsError(f"deps.toml repo name {name!r} is not a directory name")
        names.append(name)
        urls.append(_string(repo, "url", "repos[]."))
        refs.append(_string(repo, "ref", "repos[]."))
        for extra in _strings(repo, "extras", "repos[]."):
            if not _EXTRA.fullmatch(extra):
                raise DepsError(
                    f"deps.toml repo {name} extra {extra!r} is not a normalized extra name"
                )
    if len(set(names)) != len(names):
        raise DepsError(f"deps.toml names a repo twice: {names}")
    # Every value that reaches a command (as an argument, or an option's value): none may start
    # with '-', which a command could read as an option.
    arguments = {
        "isaacsim.requirement": [requirement],
        "isaacsim.index": [index],
        "isaaclab.url": [lab_url],
        "isaaclab.tag": [tag],
        "isaaclab.extras": extras,
        "pins": pins,
        "repos[].url": urls,
        "repos[].ref": refs,
    }
    for where, values in arguments.items():
        for value in values:
            if value.startswith("-"):
                raise DepsError(f"deps.toml {where} {value!r} may not start with '-'")
    for pin in pins:
        pin_name(pin)  # the check: it raises unless the pin starts with a distribution name
    return cast(Deps, data)


def pin_name(requirement: str) -> str:
    """The distribution a pin names: `wandb>=0.29,<0.30` -> `wandb`.

    Raises DepsError when the pin does not start with a PEP 508 distribution name.
    """
    name = re.split(r"[<>=!~\[(@;\s]", requirement, maxsplit=1)[0]
    if not _DIST_NAME.fullmatch(name):
        raise DepsError(f"deps.toml pin {requirement!r} must start with the name of what it pins")
    return name


def shell_assignments(deps: Deps) -> str:
    """The bash assignments an OSMO job evaluates: scalars, and arrays for the lists."""

    def scalar(name: str, value: str) -> str:
        return f"{name}={shlex.quote(value)}"

    def array(name: str, values: list[str]) -> str:
        return f"{name}=(" + " ".join(shlex.quote(v) for v in values) + ")"

    return "\n".join(
        [
            scalar("DRIVER_MIN", deps["nvidia_driver_min"]),
            array("PINS", deps["pins"]),
            array("REPO_NAMES", [r["name"] for r in deps["repos"]]),
            array("REPO_URLS", [r["url"] for r in deps["repos"]]),
            # One word per repo: its extras joined as pip spells them, empty without any.
            array("REPO_EXTRAS", [",".join(r["extras"]) for r in deps["repos"]]),
        ]
    )


def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[0] != "shell":
        print("usage: deps.py shell DEPS_TOML", file=sys.stderr)
        return 2
    path = Path(argv[1])
    try:
        out = shell_assignments(load(path))
    except (DepsError, OSError, tomllib.TOMLDecodeError) as e:
        print(f"deps.py: {path}: {e}", file=sys.stderr)
        return 1
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
