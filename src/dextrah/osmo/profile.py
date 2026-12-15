"""A site profile: what the submitter cannot know about an OSMO cluster.

Every value is required; nothing here has a default. A profile is a TOML file:

    pool = "<default OSMO pool>"
    priority = "<OSMO priority>"
    wandb_entity = "<W&B entity>"      # the job's WANDB_ENTITY, for entrypoints that read it

    [resources]                   # per job, unless the submission gives its own
    cpu = 50
    memory = "200Gi"
    storage = "512Gi"

    [credentials.wandb]           # the OSMO credential holding the W&B API key
    name = "<credential>"
    key = "<payload key>"

    [credentials.git]             # optional: a read token for one git host, for private repos
    name = "<credential>"
    key = "<payload key>"
    host = "<git host>"

The job's image is not the site's: it is deps.toml's `image`, Isaac Lab's public image.

wandb_entity becomes the job's WANDB_ENTITY. An entrypoint with its own entity flag decides for
itself: scripts/rl/train.py takes --wandb_entity (default: WANDB_ENTITY, so this profile's wandb_entity), so a
recipe for another entity passes it after `--`.
"""

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dextrah.osmo import SubmitError

_HOST = re.compile(r"[A-Za-z0-9.-]+(:[0-9]+)?")


@dataclass(frozen=True)
class Credential:
    """An OSMO credential and the key of its payload the job reads."""

    name: str
    key: str


@dataclass(frozen=True)
class GitCredential(Credential):
    """A read token for the private repositories on one git host."""

    host: str


@dataclass(frozen=True)
class SiteProfile:
    path: Path
    pool: str
    priority: str
    wandb_entity: str
    cpu: int
    memory: str
    storage: str
    wandb: Credential
    git: GitCredential | None


def _need(table: dict[str, Any], key: str, where: str, path: Path) -> Any:
    if key not in table:
        raise SubmitError(f"{path}: the site profile has no {where}{key}")
    return table[key]


def _str(table: dict[str, Any], key: str, where: str, path: Path) -> str:
    value = _need(table, key, where, path)
    if not isinstance(value, str) or not value:
        raise SubmitError(f"{path}: {where}{key} must be a non-empty string, got {value!r}")
    return value


def _int(table: dict[str, Any], key: str, where: str, path: Path) -> int:
    value = _need(table, key, where, path)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise SubmitError(f"{path}: {where}{key} must be a positive integer, got {value!r}")
    return value


def _table(
    table: dict[str, Any], key: str, where: str, path: Path, keys: set[str]
) -> dict[str, Any]:
    """A table holding only `keys`: a misspelled key fails here, not as a missing credential."""
    value = _need(table, key, where, path)
    if not isinstance(value, dict):
        raise SubmitError(f"{path}: {where}{key} must be a table, got {value!r}")
    unknown = sorted(set(value) - keys)
    if unknown:
        raise SubmitError(f"{path}: unknown keys {unknown} in {where}{key}")
    return value


def load_profile(path: Path) -> SiteProfile:
    """Read and check a site profile; a missing, unknown or mistyped key fails, naming it."""
    with open(path, "rb") as f:
        data = tomllib.load(f)
    known = {"pool", "priority", "wandb_entity", "resources", "credentials"}
    unknown = sorted(set(data) - known)
    if unknown:
        raise SubmitError(f"{path}: unknown site profile keys {unknown}")
    resources = _table(data, "resources", "", path, {"cpu", "memory", "storage"})
    credentials = _table(data, "credentials", "", path, {"wandb", "git"})
    wandb = _table(credentials, "wandb", "credentials.", path, {"name", "key"})
    git_credential = None
    if "git" in credentials:
        git = _table(credentials, "git", "credentials.", path, {"name", "key", "host"})
        host = _str(git, "host", "credentials.git.", path)
        if not _HOST.fullmatch(host):
            raise SubmitError(f"{path}: credentials.git.host must be a host name, got {host!r}")
        git_credential = GitCredential(
            name=_str(git, "name", "credentials.git.", path),
            key=_str(git, "key", "credentials.git.", path),
            host=host,
        )
    return SiteProfile(
        path=path,
        pool=_str(data, "pool", "", path),
        priority=_str(data, "priority", "", path),
        wandb_entity=_str(data, "wandb_entity", "", path),
        cpu=_int(resources, "cpu", "resources.", path),
        memory=_str(resources, "memory", "resources.", path),
        storage=_str(resources, "storage", "resources.", path),
        wandb=Credential(
            name=_str(wandb, "name", "credentials.wandb.", path),
            key=_str(wandb, "key", "credentials.wandb.", path),
        ),
        git=git_credential,
    )
