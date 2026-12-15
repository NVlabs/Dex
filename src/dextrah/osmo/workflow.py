"""Mounts, the output, delivered files, and the OSMO workflow spec of one job.

A mount or the output is `URL:PATH`: OSMO stages the URL and entry.sh links it at PATH, a
relative PATH under the workspace root `/root/dex_ws` (so `dex/<path>` addresses this
repository and a caller never spells out the layout).
"""

import base64
import posixpath
import re
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from dextrah.osmo import SubmitError

WORKSPACE_ROOT = "/root/dex_ws"
# Where OSMO stages the Nth input: <OSMO_INPUT_ROOT>/N.
OSMO_INPUT_ROOT = "/osmo/data/input"
# entry.sh is delivered here, and every --file beside it by basename.
DELIVERY_DIR = "/tmp"
ENTRY = "entry.sh"
# OSMO renders the spec, and every file it delivers, through Jinja. These are the only Jinja
# expressions a spec may carry: the tokens OSMO itself fills.
OSMO_TOKENS = ("{{output}}", "{{workflow_id}}")
_JINJA = re.compile(r"\{\{|\{%|\{#")
# OSMO requires a workflow name to start with a letter.
_WORKFLOW_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")
# A whole number of days, hours or minutes: the part of OSMO's duration syntax a run cap needs.
_EXEC_TIMEOUT = re.compile(r"[1-9][0-9]*[dhm]")
# A command's leading VAR=value tokens, its per-job environment, can carry credentials.
_ENV_PREFIX = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")


@dataclass(frozen=True)
class Link:
    """A staged URL and the container path entry.sh links it at."""

    url: str
    path: str

    @property
    def destination(self) -> str:
        """The absolute, normalized container path."""
        path = self.path if self.path.startswith("/") else f"{WORKSPACE_ROOT}/{self.path}"
        return posixpath.normpath(path)

    def __str__(self) -> str:
        return f"{self.url}:{self.path}"


def parse_link(value: str, flag: str) -> Link:
    """`URL:PATH`. PATH is colon-free, so the last colon is the separator; a URL with a port
    (`swift://host:9000/bucket/`) still parses because its URL part keeps a `/` after the host,
    which a URL alone split at its port does not."""
    shape = (
        f"{flag} must be URL:PATH (a scheme://host/... URL and a container path, "
        f"<repo>/... for a repository in the workspace), got {value!r}"
    )
    if "\n" in value or "\r" in value:
        raise SubmitError(shape)
    scheme, separator, rest = value.partition("://")
    if not scheme or not separator:
        raise SubmitError(f"{shape}: the URL needs a scheme://")
    url_rest, separator, path = rest.rpartition(":")
    if not separator or "/" not in url_rest:
        raise SubmitError(f"{shape}: a URL alone has no destination")
    if not path or path.startswith("//"):
        raise SubmitError(f"{shape}: the destination must be a path")
    return Link(url=f"{scheme}://{url_rest}", path=path)


def overlapping(links: list[Link]) -> tuple[Link, Link] | None:
    """The first two links whose destinations are equal or nested, if any."""
    for i, first in enumerate(links):
        for second in links[i + 1 :]:
            common = posixpath.commonpath((first.destination, second.destination))
            if common in (first.destination, second.destination):
                return first, second
    return None


def check_links(mounts: list[Link], output: Link | None) -> None:
    """Refuse destinations entry.sh cannot link as written: overlapping ones, and a path that is
    not already normalized (a trailing `/`, a `.` or `..` component, a doubled `/`), since
    entry.sh links the path as given while the checks here compare normalized ones."""
    links = mounts + ([output] if output else [])
    pair = overlapping(links)
    if pair is not None:
        raise SubmitError(
            f"mount and output destinations may not be equal or nested: {pair[0]} and {pair[1]}"
        )
    for link in links:
        if link.path != posixpath.normpath(link.path) or ".." in link.path.split("/"):
            raise SubmitError(
                f"a mount or output PATH must be normalized (no trailing '/', no '.' or '..' "
                f"component), got {link.path!r}"
            )


def check_jinja_free(text: str, source: str) -> None:
    """A delivered file (OSMO renders it through Jinja) holds no Jinja delimiter."""
    for number, line in enumerate(text.splitlines(), start=1):
        if _JINJA.search(line):
            raise SubmitError(
                f"{source}:{number} holds a Jinja delimiter ({{{{, {{% or {{#), which OSMO would "
                f"render; spell it another way (bash's ${{#a[@]}} as "
                f'[[ -n "${{a[*]:-}}" ]]): {line.strip()}'
            )


def check_file(path: Path) -> None:
    """A file to deliver: it exists and holds no Jinja delimiter OSMO would render."""
    if not path.is_file():
        raise SubmitError(f"--file must name an existing file, got {path}")
    if path.name == ENTRY:
        raise SubmitError(f"--file {path}: {ENTRY} is the job's own entry script")
    check_jinja_free(path.read_text(), f"--file {path}")


def command_line(argv: list[str]) -> str:
    """argv as the shell text the job evaluates. Leading VAR=value tokens stay assignments (the
    name bare, the value quoted), where shlex.join would quote one into a command name."""
    words = []
    prefix = True
    for token in argv:
        prefix = prefix and _ENV_PREFIX.match(token) is not None
        if prefix:
            name, _, value = token.partition("=")
            words.append(f"{name}={shlex.quote(value)}")
        else:
            words.append(shlex.quote(token))
    return " ".join(words)


def shown_command(command: str) -> str:
    """The command for a log line, the submitter's and the job's: leading VAR=value tokens by
    name only, and a `--flag=value` over 80 characters (the launcher's base64 recipe) by length.
    The spec itself carries the command in full: secrets belong in OSMO credentials."""
    tokens = []
    prefix = True
    for token in shlex.split(command):
        prefix = prefix and _ENV_PREFIX.match(token) is not None
        flag, equals, value = token.partition("=")
        if prefix:
            token = f"{flag}=***"
        elif flag.startswith("--") and equals and len(value) > 80:
            token = f"{flag}=<{len(value)} characters>"
        tokens.append(token)
    return " ".join(tokens)


def check_workflow_name(name: str) -> None:
    if not _WORKFLOW_NAME.fullmatch(name):
        raise SubmitError(
            f"a workflow name starts with a letter and holds letters, digits, '-' and '_', "
            f"got {name!r}"
        )


def check_exec_timeout(value: str) -> None:
    if not _EXEC_TIMEOUT.fullmatch(value):
        raise SubmitError(
            "--exec_timeout must be a whole number of days, hours or minutes (e.g. 8h, 3d), "
            f"got {value!r}"
        )


def _b64(text: str) -> str:
    return base64.b64encode(text.encode()).decode()


@dataclass(frozen=True)
class JobSpec:
    """Everything one job's workflow spec says."""

    name: str
    image: str
    command: str
    num_gpus: int
    cpu: int
    memory: str
    storage: str
    # Read by entry.sh: where to clone this repository from, at which commit, and the commits
    # the submission pinned for the deps.toml repositories (`name=commit ...`).
    repo_url: str
    commit: str
    repo_refs: str
    wandb_entity: str
    # {OSMO credential: {environment variable: payload key}, or a directory for its payload files}
    credentials: dict[str, dict[str, str] | str]
    git_host: str | None
    mounts: tuple[Link, ...] = ()
    output: Link | None = None
    files: tuple[str, ...] = ()
    exec_timeout: str | None = None


def render(spec: JobSpec, *, show_command: bool = True) -> str:
    """The workflow spec as OSMO takes it. `files` are basenames the submitter stages beside the
    spec (the osmo CLI resolves a `localpath` against its working directory). Without
    show_command, COMMAND_B64 holds a placeholder: the spec to print, not to submit."""
    environment = {
        "ACCEPT_EULA": "Y",
        "OMNI_KIT_ACCEPT_EULA": "YES",
        "NVIDIA_DRIVER_CAPABILITIES": "all",
        "__NV_PRIME_RENDER_OFFLOAD": "1",
        "NCCL_CUMEM_ENABLE": "0",
        "NO_NUCLEUS": "Y",
        # Line-buffered: block buffering makes a healthy hours-long run look frozen in the log.
        "PYTHONUNBUFFERED": "1",
        # Fabric issues at WARN (INFO is too noisy), and a desynced collective becomes a
        # rank-attributed traceback instead of a silent hang.
        "NCCL_DEBUG": "WARN",
        "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
        "WANDB_ENTITY": spec.wandb_entity,
        # base64, so quotes, spaces and YAML-special characters survive the spec.
        "COMMAND_B64": _b64(spec.command) if show_command else "<the command above>",
        # What the job prints for it.
        "COMMAND_SHOWN_B64": _b64(shown_command(spec.command)),
        "MOUNTS_B64": _b64("\n".join(str(m) for m in spec.mounts)) if spec.mounts else "",
        "OUTPUTS_B64": _b64(str(spec.output)) if spec.output else "",
        "DEX_IMAGE": spec.image,
        "DEX_REPO_URL": spec.repo_url,
        "DEX_COMMIT": spec.commit,
        "DEX_REPO_REFS": spec.repo_refs,
        "DEX_GIT_HOST": spec.git_host or "",
        "DEX_WORKSPACE_ROOT": WORKSPACE_ROOT,
        "DEX_INPUT_ROOT": OSMO_INPUT_ROOT,
        "OSMO_WORKFLOW_ID": "{{workflow_id}}",
        "OSMO_WORKFLOW_NAME": spec.name,
    }
    task: dict[str, Any] = {
        "name": "main",
        "image": spec.image,
        "command": ["bash"],
        # With an output, OSMO fills {{output}} with the task's output staging directory.
        "args": [f"{DELIVERY_DIR}/{ENTRY}"] + (["{{output}}"] if spec.output else []),
        "credentials": spec.credentials,
        "environment": environment,
        "files": [{"localpath": ENTRY, "path": f"{DELIVERY_DIR}/{ENTRY}"}]
        + [{"localpath": name, "path": f"{DELIVERY_DIR}/{name}"} for name in spec.files],
    }
    # OSMO rejects an empty inputs: or outputs: key; the Nth input stages at /osmo/data/input/N.
    if spec.mounts:
        task["inputs"] = [{"url": m.url} for m in spec.mounts]
    if spec.output:
        task["outputs"] = [{"url": spec.output.url}]
    workflow: dict[str, Any] = {"name": spec.name}
    if spec.exec_timeout is not None:
        workflow["timeout"] = {"exec_timeout": spec.exec_timeout}
    workflow["tasks"] = [task]
    workflow["resources"] = {
        "default": {
            "gpu": spec.num_gpus,
            "cpu": spec.cpu,
            "memory": spec.memory,
            "storage": spec.storage,
        }
    }
    text = yaml.safe_dump({"workflow": workflow}, sort_keys=False, width=1_000_000)
    stripped = _strip_tokens(text)
    stray = _JINJA.search(stripped)
    if stray is not None:
        # Line numbers of the stripped text are the spec's: the tokens span no line break.
        line = stripped.count("\n", 0, stray.start()) + 1
        raise SubmitError(
            f"the workflow spec of {spec.name} holds a Jinja delimiter OSMO would render "
            f"(line {line}: {text.splitlines()[line - 1].strip()})"
        )
    return text


def _strip_tokens(text: str) -> str:
    for token in OSMO_TOKENS:
        text = text.replace(token, "")
    return text
