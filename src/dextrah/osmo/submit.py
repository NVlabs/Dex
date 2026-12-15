"""Submit commands to OSMO from this checkout.

Before anything is submitted:
- the checkout's HEAD must be on a branch of origin and its tracked files clean (the job clones
  that commit, so it would not run local edits), apart from the files the jobs carry
  themselves, such as the recipe the launcher ships;
- every deps.toml branch ref is resolved to its commit with the submitter's own git access, so
  every job of the submission clones the same code;
- the image is deps.toml's `image`, Isaac Lab's public image of this checkout's stack.

What provisions the job, deps.toml and entry.sh, is read from that commit, so
edits submitted with --allow_dirty change nothing the job runs.

The spec carries the command in full (base64): a log shows it masked, but secrets belong in OSMO
credentials, not in a command's VAR=value prefix.
"""

import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from dextrah import deps as deps_toml
from dextrah.osmo import SubmitError
from dextrah.osmo.profile import SiteProfile
from dextrah.osmo.workflow import (
    ENTRY,
    JobSpec,
    Link,
    check_exec_timeout,
    check_file,
    check_jinja_free,
    check_links,
    check_workflow_name,
    render,
    shown_command,
)

# Repository paths, read at the submitted commit.
ENTRY_SH = f"src/dextrah/osmo/{ENTRY}"
DEPS_TOML = "deps.toml"
_SCP_URL = re.compile(r"(?P<user>[^@/]+)@(?P<host>[^:/]+):/?(?P<path>.+)")


@dataclass(frozen=True)
class Job:
    """One workflow: its name and the command it runs from the workspace root."""

    name: str
    command: str


@dataclass(frozen=True)
class Submission:
    profile: SiteProfile
    checkout: Path
    jobs: list[Job]
    num_gpus: int
    # None takes the profile's value.
    pool: str | None = None
    priority: str | None = None
    cpu: int | None = None
    memory: str | None = None
    storage: str | None = None
    mounts: list[Link] = field(default_factory=list)
    # {OSMO credential: the directory its payload keys are written to as files}, beside the
    # profile's credentials (the launcher's per-scheme asset-tree credentials).
    credential_mounts: dict[str, str] = field(default_factory=dict)
    output: Link | None = None
    files: list[Path] = field(default_factory=list)
    seeds: int = 1
    exec_timeout: str | None = None
    # Files the jobs carry themselves (the launcher's recipe): their edits are not refused.
    shipped: list[Path] = field(default_factory=list)
    allow_dirty: bool = False
    # {deps.toml repo: commit}, taken in place of what the repo's ref names now.
    dep_commits: dict[str, str] = field(default_factory=dict)
    # The jobs join jobs already running (one resubmitted PBT policy), which must run the same
    # code: every repo that tracks a branch needs a dep_commits entry, as the branch may have
    # moved since those jobs cloned it.
    require_dep_commits: bool = False


def git(*args: str, cwd: Path | None = None, strip: bool = True) -> str:
    # A missing credential fails here with git's message, never waits at a prompt.
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    result = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, env=env)
    if result.returncode != 0:
        raise SubmitError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout.strip() if strip else result.stdout


def osmo(*args: str) -> str:
    """`osmo <args>`'s output; a failure (not logged in, no CLI) is an error."""
    try:
        result = subprocess.run(["osmo", *args], capture_output=True, text=True)
    except FileNotFoundError as e:
        raise SubmitError("the osmo CLI is not installed") from e
    if result.returncode != 0:
        raise SubmitError(f"osmo {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout


def _spec_file(name: str) -> str:
    return f"{name}.workflow.yaml"


def submitted_commit(checkout: Path, *, shipped: list[Path], allow_dirty: bool) -> str:
    """The commit a job clones: HEAD, on a branch of origin, with clean tracked files."""
    git("fetch", "-q", "--prune", "origin", cwd=checkout)
    commit = git("rev-parse", "HEAD", cwd=checkout)
    if not git("branch", "-r", "--contains", commit, "--list", "origin/*", cwd=checkout):
        raise SubmitError(
            f"{checkout}: HEAD {commit[:10]} is on no branch of origin; push it first, since the "
            "job clones it from there"
        )
    root = checkout.resolve()
    shipped_names = {
        str(p.resolve().relative_to(root)) for p in shipped if p.resolve().is_relative_to(root)
    }
    # Tracked files that differ from HEAD, staged or not.
    # NUL-separated: git quotes a path with unusual characters in its line output.
    out = git("diff", "--name-only", "-z", "HEAD", cwd=checkout, strip=False)
    changed = [path for path in out.split("\0") if path]
    edited = [path for path in changed if path not in shipped_names]
    if edited:
        message = (
            f"{checkout} has uncommitted edits the job does not run, since it clones and is "
            f"provisioned from {commit[:10]}: {', '.join(edited)}"
        )
        if not allow_dirty:
            raise SubmitError(f"{message}. Commit and push them, or pass --allow_dirty")
        print(f"WARNING: {message} (--allow_dirty)")
    return commit


def _has_userinfo(url: str) -> bool:
    return "@" in url.split("/", 3)[2]


def job_url(url: str) -> str:
    """The https form of a remote URL, which the job fetches with its git credential (if any).

    ssh://user@host[:port]/path and user@host:path become https://host/path; an https URL is kept.
    """
    if url.startswith("https://"):
        authority = url.split("/", 3)[2]
        if _has_userinfo(url):
            shown = url.replace(authority, "***@" + authority.rpartition("@")[2], 1)
            raise SubmitError(f"the remote URL {shown} carries credentials; the job may not")
        return url
    if url.startswith("ssh://"):
        host_part, _, path = url[len("ssh://") :].partition("/")
        host = host_part.rpartition("@")[2].split(":")[0]
        return f"https://{host}/{path}"
    scp = _SCP_URL.fullmatch(url)
    if scp is not None:
        return f"https://{scp['host']}/{scp['path']}"
    raise SubmitError(f"the remote URL {url!r} is neither https nor ssh; the job cannot fetch it")


def branch_tip(repo: deps_toml.Repo, cwd: Path) -> str:
    """The commit a deps.toml repo's branch names now, with the submitter's git access (run from
    `cwd`, so its URL rewrites apply)."""
    branch = f"refs/heads/{repo['ref']}"
    # ls-remote reads its argument as a pattern: take only the exact branch's line.
    out = git("ls-remote", repo["url"], branch, cwd=cwd)
    heads = [line.split()[0] for line in out.splitlines() if line.split()[1:] == [branch]]
    if len(heads) != 1:
        raise SubmitError(
            f"deps.toml repo {repo['name']}: ref {repo['ref']!r} names no branch of "
            f"{repo['url']}; a ref is a branch name or a full commit"
        )
    return heads[0]


def pinned_refs(
    repos: list[deps_toml.Repo], cwd: Path, commits: dict[str, str], *, require_commits: bool
) -> dict[str, str]:
    """Each deps.toml repo's commit: the one `commits` gives it, else its ref's (a commit as it
    is, a branch's tip now). With `require_commits`, a repo that tracks a branch must be in
    `commits`."""
    names = [repo["name"] for repo in repos]
    unknown = sorted(set(commits) - set(names))
    if unknown:
        raise SubmitError(f"--dep_commit names {unknown}; deps.toml lists {names}")
    for name, commit in commits.items():
        if not deps_toml.COMMIT.fullmatch(commit):
            raise SubmitError(f"--dep_commit {name}={commit}: give the full 40-character commit")
    tracking = [
        repo
        for repo in repos
        if repo["name"] not in commits and not deps_toml.COMMIT.fullmatch(repo["ref"])
    ]
    if require_commits and tracking:
        raise SubmitError(
            f"deps.toml repos {[repo['name'] for repo in tracking]} track branches, which may "
            "have moved since the running jobs cloned them; pass each one's commit from their "
            "submission summary or workspace-snapshot.yaml: --dep_commit NAME=COMMIT"
        )
    # deps.toml's refs, in its order; then the tracked branches' tips; then the given commits.
    pins = {repo["name"]: repo["ref"] for repo in repos}
    pins.update({repo["name"]: branch_tip(repo, cwd) for repo in tracking})
    pins.update(commits)
    return pins


@dataclass(frozen=True)
class Provision:
    """What a submission's jobs run, all read at the submitted commit."""

    commit: str
    repo_url: str
    entry_sh: str
    image: str
    pins: dict[str, str]


def provision(s: Submission) -> Provision:
    """The commit the jobs clone, and what that commit provisions them with."""
    commit = submitted_commit(s.checkout, shipped=s.shipped, allow_dirty=s.allow_dirty)

    def at_commit(path: str) -> str:
        return git("show", f"{commit}:{path}", cwd=s.checkout, strip=False)

    deps = deps_toml.loads(at_commit(DEPS_TOML))
    entry_sh = at_commit(ENTRY_SH)
    check_jinja_free(entry_sh, f"{ENTRY_SH} at {commit[:10]}")
    # The job clones them over plain https, with the token of the profile's git host at most.
    for repo in deps["repos"]:
        if not repo["url"].startswith("https://") or _has_userinfo(repo["url"]):
            raise SubmitError(
                f"deps.toml repo {repo['name']}: the job clones a plain https URL, without "
                "credentials in it"
            )
    return Provision(
        commit=commit,
        # As configured: the submitter's own URL rewrites (insteadOf) do not reach the job.
        repo_url=job_url(git("config", "--get", "remote.origin.url", cwd=s.checkout)),
        entry_sh=entry_sh,
        image=deps["image"],
        pins=pinned_refs(
            deps["repos"], s.checkout, s.dep_commits, require_commits=s.require_dep_commits
        ),
    )


def job_credentials(
    profile: SiteProfile, credential_mounts: dict[str, str]
) -> dict[str, dict[str, str] | str]:
    """{OSMO credential: {environment variable: payload key}, or a directory for its payload
    files}: one profile credential may carry both of its keys.

    entry.sh keeps each of these variables out of the setup steps' environment (GIT_TOKEN
    entirely, WANDB_API_KEY until the command): a new one needs the same there."""
    variables: dict[str, dict[str, str]] = {}
    variables.setdefault(profile.wandb.name, {})["WANDB_API_KEY"] = profile.wandb.key
    if profile.git is not None:
        variables.setdefault(profile.git.name, {})["GIT_TOKEN"] = profile.git.key
    shared = sorted(variables.keys() & credential_mounts.keys())
    if shared:
        raise SubmitError(
            f"OSMO credentials {shared} are both the site profile's {profile.path} and mounted "
            "as files; a job takes each credential once"
        )
    return {**variables, **credential_mounts}


def check_registered(credentials: dict[str, dict[str, str] | str]) -> None:
    """Every credential the job names is registered for this OSMO account."""
    registered = osmo("credential", "list")
    missing = [n for n in credentials if not re.search(rf"^{re.escape(n)}\s", registered, re.M)]
    if missing:
        raise SubmitError(
            f"OSMO credentials {missing} are not registered for this account (osmo credential "
            "set <name> --type GENERIC --payload-file <key>=<file>)"
        )


def workflows(s: Submission) -> list[tuple[Job, str]]:
    """Each (job, workflow name) to submit, after checking the submission's own inputs."""
    for job in s.jobs:
        check_workflow_name(job.name)
    if s.seeds < 1:
        raise SubmitError(f"--seeds must be a positive integer, got {s.seeds}")
    if s.output is not None and len(s.jobs) * s.seeds > 1:
        raise SubmitError("--output takes one job: every job would upload to the same URL")
    check_links(s.mounts, s.output)
    if s.exec_timeout is not None:
        check_exec_timeout(s.exec_timeout)
    names = [f.name for f in s.files]
    if len(set(names)) != len(names):
        raise SubmitError(f"delivered files must have distinct names, got {names}")
    for path in s.files:
        check_file(path)
    named = [
        (job, f"{job.name}-seed_{seed}" if s.seeds > 1 else job.name)
        for job in s.jobs
        for seed in range(1, s.seeds + 1)
    ]
    clashes = sorted({_spec_file(name) for _, name in named} & set(names))
    if clashes:
        raise SubmitError(f"delivered files {clashes} have the names of workflow specs")
    return named


def print_summary(s: Submission, provisioned: Provision, pool: str, priority: str) -> None:
    print("=== OSMO submission ===")
    print(f"  profile:  {s.profile.path}")
    print(f"  pool:     {pool} ({priority})")
    print(f"  image:    {provisioned.image}")
    print(f"  code:     {provisioned.repo_url} @ {provisioned.commit[:10]}")
    # In full: a resubmission joining these jobs passes them back (--dep_commit).
    for name, pin in provisioned.pins.items():
        print(f"  {name + ':':9} {pin}")
    for mount in s.mounts:
        print(f"  mount:    {mount.url} -> {mount.destination}")
    if s.output is not None:
        print(f"  output:   {s.output.destination} -> {s.output.url}")


def submit(submission: Submission, *, dry_run: bool) -> int:
    """Submit every job (each `seeds` times); returns the first failing osmo exit status, else 0."""
    s = submission
    profile = s.profile
    named = workflows(s)
    provisioned = provision(s)
    credentials = job_credentials(profile, s.credential_mounts)
    pool = s.pool if s.pool is not None else profile.pool
    priority = s.priority if s.priority is not None else profile.priority
    print_summary(s, provisioned, pool, priority)
    if not dry_run:
        check_registered(credentials)

    with tempfile.TemporaryDirectory(prefix="dextrah-osmo-") as staging:
        stage = Path(staging)
        (stage / ENTRY).write_text(provisioned.entry_sh)
        for path in s.files:
            shutil.copy2(path, stage / path.name)
        for index, (job, name) in enumerate(named):
            spec = JobSpec(
                name=name,
                image=provisioned.image,
                command=job.command,
                num_gpus=s.num_gpus,
                cpu=s.cpu if s.cpu is not None else profile.cpu,
                memory=s.memory if s.memory is not None else profile.memory,
                storage=s.storage if s.storage is not None else profile.storage,
                repo_url=provisioned.repo_url,
                commit=provisioned.commit,
                # DEX_REPO_REFS, which entry.sh reads and checks again.
                repo_refs=" ".join(f"{n}={c}" for n, c in provisioned.pins.items()),
                wandb_entity=profile.wandb_entity,
                credentials=credentials,
                git_host=profile.git.host if profile.git else None,
                mounts=tuple(s.mounts),
                output=s.output,
                files=tuple(f.name for f in s.files),
                exec_timeout=s.exec_timeout,
            )
            spec_file = stage / _spec_file(name)
            spec_file.write_text(render(spec))
            argv = ["osmo", "workflow", "submit", spec_file.name, "--pool", pool]
            argv += ["--priority", priority]
            print(f"[submit] {name}: {shown_command(job.command)}")
            if dry_run:
                print(f"[dry-run] {' '.join(argv)}")
                if index == 0:  # the others differ only in their name and command
                    print(render(spec, show_command=False))
                continue
            result = subprocess.run(argv, cwd=stage)
            if result.returncode != 0:
                return result.returncode
    return 0
