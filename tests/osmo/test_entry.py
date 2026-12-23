"""dextrah.osmo's entry.sh, run with its workspace root and input staging under a tmp dir.

The dex it clones is a local repository holding this checkout's deps.py, a deps.toml naming one
local repo (dep-a) and a stub scripts/apply_isaac_patches.sh; `uv` and `nvidia-smi` are stubs on
PATH, and the image's venv is a directory with an empty `bin/activate`. The stubs log each call:
its arguments and whether the git token, its credential store and the W&B key are in reach.
dextrah and the snapshot module come from this checkout (PYTHONPATH), as the job's installed ones
would.
"""

import base64
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from dextrah.osmo.workflow import shown_command

REPO_ROOT = Path(__file__).resolve().parents[2]
ENTRY_SH = REPO_ROOT / "src" / "dextrah" / "osmo" / "entry.sh"
SRC = REPO_ROOT / "src"
# Appends one call to $STUB_LOG: `call=NAME`, then its arguments and what it can reach.
STUB = """#!/bin/bash
{{
    echo "call={name}"
    echo "args=$*"
    [ -n "${{DEX_GIT_STORE:-}}" ] && [ -f "$DEX_GIT_STORE" ] && echo "credentials=present" \\
        || echo "credentials=absent"
    env | grep -q '^GIT_TOKEN=' && echo "token_env=present" || echo "token_env=absent"
    env | grep -q '^WANDB_API_KEY=' && echo "wandb_env=present" || echo "wandb_env=absent"
}} >> "$STUB_LOG"
"""
DEPS_TOML = """python = "3.12"
nvidia_driver_min = "580.65.06"
pins = ["setuptools>=64,<80"]
image = "registry.example/isaac-lab:3.0.0@sha256:{digest}"
{repos}

[isaacsim]
requirement = "isaacsim==6.1.0.0"
index = "https://pypi.nvidia.com"

[isaaclab]
url = "https://github.com/isaac-sim/IsaacLab.git"
tag = "v3.0.0"
commit = "{lab}"
extras = []
"""


IMAGE = f"registry.example/isaac-lab:3.0.0@sha256:{'2' * 64}"


def b64(text):
    return base64.b64encode(text.encode()).decode()


def git(*args, cwd=None):
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def commit_all(work):
    git("add", ".", cwd=work)
    git("commit", "-q", "-m", "c", cwd=work)
    return git("rev-parse", "HEAD", cwd=work)


@pytest.fixture()
def dep(tmp_path):
    """The deps.toml repo dep-a: (its bare remote, its commit)."""
    work = tmp_path / "dep-work"
    work.mkdir()
    (work / "setup.py").write_text("")
    git("init", "-q", "-b", "main", cwd=work)
    commit = commit_all(work)
    bare = tmp_path / "dep-a.git"
    git("clone", "-q", "--bare", str(work), str(bare))
    return bare, commit


def dex_remote(tmp_path, repos):
    """A dex remote holding deps.py, a deps.toml listing REPOS and the stub patch script; (path,
    its commit)."""
    work = tmp_path / "work"
    (work / "scripts").mkdir(parents=True)
    (work / "src" / "dextrah").mkdir(parents=True)
    shutil.copy2(SRC / "dextrah" / "deps.py", work / "src" / "dextrah" / "deps.py")
    (work / "deps.toml").write_text(DEPS_TOML.format(lab="1" * 40, digest="2" * 64, repos=repos))
    (work / "scripts" / "apply_isaac_patches.sh").write_text(STUB.format(name="patch"))
    git("init", "-q", "-b", "main", cwd=work)
    commit = commit_all(work)
    bare = tmp_path / "dex.git"
    git("clone", "-q", "--bare", str(work), str(bare))
    return bare, commit


@pytest.fixture()
def remote(tmp_path, dep):
    return dex_remote(
        tmp_path, f'[[repos]]\nname = "dep-a"\nurl = "{dep[0]}"\nref = "main"\nextras = []\n'
    )


def run_entry(tmp_path, remote, command, *args, mounts=(), output=None, **env_overrides):
    # entry.sh creates the workspace root, which the image does not have.
    workspace = tmp_path / "ws"
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    stubs = tmp_path / "stubs"
    stubs.mkdir(exist_ok=True)
    (stubs / "uv").write_text(STUB.format(name="uv"))
    (stubs / "nvidia-smi").write_text('#!/bin/bash\necho "${STUB_DRIVER:-590.48.01}"\n')
    for stub in stubs.iterdir():
        stub.chmod(0o755)
    (tmp_path / "venv" / "bin").mkdir(parents=True, exist_ok=True)
    (tmp_path / "venv" / "bin" / "activate").touch()
    bare, commit = remote
    dep_bare = tmp_path / "dep-a.git"
    refs = f"dep-a={git('rev-parse', 'main', cwd=dep_bare)}" if dep_bare.exists() else ""
    env = {
        "PATH": f"{stubs}:{os.environ['PATH']}",
        "HOME": str(home),
        "PYTHONPATH": str(SRC),
        "GIT_CONFIG_NOSYSTEM": "1",
        "STUB_LOG": str(tmp_path / "stub.log"),
        "VIRTUAL_ENV": str(tmp_path / "venv"),
        "COMMAND_B64": b64(command),
        "COMMAND_SHOWN_B64": b64(shown_command(command)),
        "MOUNTS_B64": b64("\n".join(mounts)) if mounts else "",
        "OUTPUTS_B64": b64(output) if output else "",
        "DEX_WORKSPACE_ROOT": str(workspace),
        "DEX_INPUT_ROOT": str(tmp_path / "input"),
        "DEX_REPO_URL": str(bare),
        "DEX_COMMIT": commit,
        "DEX_REPO_REFS": refs,
        "DEX_IMAGE": IMAGE,
        "DEX_GIT_HOST": "git.example",
    }
    env.update(env_overrides)
    result = subprocess.run(
        ["bash", str(ENTRY_SH), *args], env=env, capture_output=True, text=True, timeout=120
    )
    return result, workspace


def stub_calls(tmp_path):
    log = tmp_path / "stub.log"
    calls, call = [], None
    for line in log.read_text().splitlines() if log.exists() else []:
        key, _, value = line.partition("=")
        if key == "call":
            call = {}
            calls.append(call)
        call[key] = value
    return calls


def test_the_job_clones_the_commits_installs_and_patches_without_the_token(tmp_path, remote, dep):
    result, workspace = run_entry(
        tmp_path,
        remote,
        "pwd > cwd.txt; printenv WANDB_API_KEY > key.txt; exit 3",
        GIT_TOKEN="s3cret",
        WANDB_API_KEY="w4ndb",
    )
    assert result.returncode == 3, result.stdout + result.stderr
    assert git("rev-parse", "HEAD", cwd=workspace / "dex") == remote[1]
    assert git("rev-parse", "HEAD", cwd=workspace / "dep-a") == dep[1]
    reach = {"credentials": "absent", "token_env": "absent", "wandb_env": "absent"}
    assert stub_calls(tmp_path) == [
        {
            "call": "uv",
            "args": (
                f"pip install -e {workspace}/dep-a -e {workspace}/dex[dev,foveated] "
                "setuptools>=64,<80"
            ),
            **reach,
        },
        {"call": "patch", "args": "", **reach},
    ]
    assert (workspace / "cwd.txt").read_text().strip() == str(workspace)
    # The command, unlike the install steps, has the W&B key.
    assert (workspace / "key.txt").read_text().strip() == "w4ndb"
    assert "s3cret" not in result.stdout + result.stderr


def test_the_snapshot_records_the_image_and_every_checkout(tmp_path, remote, dep):
    result, workspace = run_entry(tmp_path, remote, "true")
    assert result.returncode == 0, result.stdout + result.stderr
    snapshot = json.loads((workspace / "workspace-snapshot.yaml").read_text())
    assert snapshot["image"] == IMAGE
    assert snapshot["repos"] == {
        "dex": {"url": str(remote[0]), "commit": remote[1]},
        "dep-a": {"url": str(dep[0]), "commit": dep[1]},
    }


@pytest.mark.parametrize(
    ("refs", "error"),
    [
        ("", "DEX_REPO_REFS has no commit for deps.toml repo dep-a"),
        (f"dep-b={'a' * 40}", "is not name=<full commit> for a deps.toml repo (dep-a)"),
        ("dep-a=main", "is not name=<full commit> for a deps.toml repo (dep-a)"),
        (f"dep-a={'a' * 40} dep-a={'b' * 40}", "DEX_REPO_REFS pins dep-a twice"),
    ],
)
def test_every_deps_repo_needs_exactly_one_pinned_commit(tmp_path, remote, refs, error):
    result, _ = run_entry(tmp_path, remote, "true", DEX_REPO_REFS=refs)
    assert result.returncode == 1
    assert error in result.stderr
    assert stub_calls(tmp_path) == []


def test_a_driver_older_than_deps_toml_needs_is_refused_before_installing(tmp_path, remote):
    result, _ = run_entry(tmp_path, remote, "true", STUB_DRIVER="570.86.10")
    assert result.returncode == 1
    assert "NVIDIA driver 570.86.10 is older than 580.65.06" in result.stderr
    assert stub_calls(tmp_path) == []


def test_the_command_prints_env_prefix_names_not_values(tmp_path, remote):
    result, _ = run_entry(tmp_path, remote, "API_KEY=hidden true")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "API_KEY=*** true" in result.stdout
    assert "hidden" not in result.stdout


def test_a_workspace_that_is_not_empty_is_refused(tmp_path, remote):
    (tmp_path / "ws").mkdir()
    (tmp_path / "ws" / "leftover").touch()
    result, _ = run_entry(tmp_path, remote, "true")
    assert result.returncode == 1
    assert "is not empty" in result.stderr


def test_a_spec_not_rendered_by_the_submitter_is_refused(tmp_path, remote):
    result, _ = run_entry(tmp_path, remote, "true", DEX_COMMIT="")
    assert result.returncode == 1
    assert "DEX_COMMIT unset" in result.stderr


def test_an_image_without_isaac_labs_venv_is_refused(tmp_path, remote):
    result, _ = run_entry(tmp_path, remote, "true", VIRTUAL_ENV="")
    assert result.returncode == 1
    assert "VIRTUAL_ENV unset: the job expects Isaac Lab's image" in result.stderr
    assert stub_calls(tmp_path) == []


def test_a_mount_is_linked_at_its_destination(tmp_path, remote):
    staged = tmp_path / "input" / "0"
    staged.mkdir(parents=True)
    (staged / "bank.npz").write_text("data")
    result, workspace = run_entry(
        tmp_path,
        remote,
        "cat dex/data/bank.npz",
        mounts=["swift://bucket/banks/:dex/data"],
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (workspace / "dex" / "data").resolve() == staged.resolve()
    assert "Command exited with code 0" in result.stdout


def test_a_destination_may_not_leave_the_workspace_through_a_cloned_symlink(tmp_path, remote):
    work = tmp_path / "work"
    (work / "elsewhere").symlink_to(tmp_path / "outside")
    git("add", "elsewhere", cwd=work)
    git("commit", "-q", "-m", "link", cwd=work)
    git("push", "-q", str(remote[0]), "HEAD:main", cwd=work)
    staged = tmp_path / "input" / "0"
    staged.mkdir(parents=True)
    (staged / "bank.npz").write_text("data")
    # An absolute destination in the workspace is checked as a relative one is.
    absolute = tmp_path / "ws" / "dex" / "elsewhere" / "data"
    for extra in (
        {"mounts": ["swift://bucket/banks/:dex/elsewhere/data"]},
        {"mounts": [f"swift://bucket/banks/:{absolute}"]},
        {"output": "swift://bucket/out/:dex/elsewhere/out"},
    ):
        result, workspace = run_entry(
            tmp_path, (remote[0], git("rev-parse", "HEAD", cwd=work)), "true", "/", **extra
        )
        assert result.returncode == 1, result.stdout + result.stderr
        assert "outside" in result.stderr and "through a symlink in a cloned repo" in result.stderr
        assert not (tmp_path / "outside").exists()
        shutil.rmtree(workspace)


def test_a_mount_that_staged_nothing_is_fatal(tmp_path, remote):
    result, _ = run_entry(tmp_path, remote, "true", mounts=["swift://bucket/none/:dex/x"])
    assert result.returncode == 1
    assert "staged nothing" in result.stderr


def test_the_output_path_is_linked_onto_the_staging_directory(tmp_path, remote):
    staging = tmp_path / "staging"
    staging.mkdir()
    result, workspace = run_entry(
        tmp_path,
        remote,
        "echo payload > dex/out/result.txt",
        str(staging),
        output="swift://bucket/out/:dex/out",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (workspace / "dex" / "out").resolve() == staging.resolve()
    assert (staging / "result.txt").read_text() == "payload\n"


def test_the_job_log_shows_a_long_flag_value_by_its_length(tmp_path, remote):
    command = f"true --recipe_b64={'Q' * 300} --num_gpus 4"
    result, _ = run_entry(tmp_path, remote, command)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Command:   true --recipe_b64=<300 characters> --num_gpus 4" in result.stdout


def test_a_deps_toml_that_does_not_load_stops_the_job(tmp_path, dep):
    remote = dex_remote(tmp_path, "")
    result, _ = run_entry(tmp_path, remote, "true")
    assert result.returncode == 1
    # Stopped by the failed read itself, not later by a variable it never set.
    assert result.stderr.strip().splitlines()[-1].endswith("deps.toml has no repos")
    assert stub_calls(tmp_path) == []


def test_a_deps_file_without_repos_installs_only_dex(tmp_path):
    remote = dex_remote(tmp_path, "repos = []")
    result, workspace = run_entry(tmp_path, remote, "true")
    assert result.returncode == 0, result.stdout + result.stderr
    assert [call["args"] for call in stub_calls(tmp_path)] == [
        f"pip install -e {workspace}/dex[dev,foveated] setuptools>=64,<80",
        "",
    ]


def test_a_repo_is_installed_with_the_extras_deps_toml_selects(tmp_path, dep):
    repos = f'[[repos]]\nname = "dep-a"\nurl = "{dep[0]}"\nref = "main"\nextras = ["x", "y-z"]\n'
    result, workspace = run_entry(tmp_path, dex_remote(tmp_path, repos), "true")
    assert result.returncode == 0, result.stdout + result.stderr
    assert stub_calls(tmp_path)[0]["args"] == (
        f"pip install -e {workspace}/dep-a[x,y-z] -e {workspace}/dex[dev,foveated] "
        "setuptools>=64,<80"
    )


def test_the_users_own_git_files_are_left_alone(tmp_path, remote):
    home = tmp_path / "home"
    home.mkdir()
    (home / ".git-credentials").write_text("https://me:mine@example.org\n")
    (home / ".gitconfig").write_text("[user]\n\tname = me\n")
    result, _ = run_entry(tmp_path, remote, "true", GIT_TOKEN="s3cret")
    assert result.returncode == 0, result.stdout + result.stderr
    assert (home / ".git-credentials").read_text() == "https://me:mine@example.org\n"
    assert (home / ".gitconfig").read_text() == "[user]\n\tname = me\n"
