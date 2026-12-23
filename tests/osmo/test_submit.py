"""dextrah.osmo.submit against local git remotes and a fake osmo CLI.

The remotes are bare repositories behind https://git.example/, which a test git config rewrites
to local paths (as a submitter's own insteadOf rules would to ssh): the checkout's origin stays
the https URL the job fetches, while every git command of the submission reaches the local repo.
"""

import base64
import os
import subprocess
from pathlib import Path

import pytest
import yaml

from dextrah import deps as deps_toml
from dextrah.osmo import SubmitError
from dextrah.osmo.profile import load_profile
from dextrah.osmo.submit import Job, Submission, job_url, submit
from dextrah.osmo.workflow import parse_link

REPO_ROOT = Path(__file__).resolve().parents[2]
HOST = "https://git.example/"
PROFILE = """
pool = "pool-a"
priority = "LOW"
wandb_entity = "team"

[resources]
cpu = 8
memory = "64Gi"
storage = "100Gi"

[credentials.wandb]
name = "wandb-auth"
key = "wandb_pass"

[credentials.git]
name = "pat"
key = "token"
host = "git.example"
"""
FAKE_OSMO = """#!/usr/bin/env bash
if [ "$1 $2" = "credential list" ]; then
    # The real CLI's layout: a version banner, a header, then one credential per line.
    echo "WARNING: New client 6.4.0 available."
    printf '%-16s %-10s %-35s %s\\n' Name Type Profile Local
    echo "====================================================================="
    for name in $FAKE_OSMO_CREDENTIALS; do printf '%-16s %-10s\\n' "$name" GENERIC; done
    exit 0
fi
n=$(ls "$FAKE_OSMO_LOG" | wc -l)
mkdir "$FAKE_OSMO_LOG/$n"
printf '%s\\n' "$@" > "$FAKE_OSMO_LOG/$n/argv"
ls > "$FAKE_OSMO_LOG/$n/cwd"
cp "$3" "$FAKE_OSMO_LOG/$n/spec.yaml"
cp entry.sh "$FAKE_OSMO_LOG/$n/entry.sh"
"""


def git(*args, cwd=None):
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


def bare_repo(root: Path, name: str, branch: str, files: dict[str, str]) -> str:
    """A bare remote at <root>/remotes/<name>.git whose `branch` holds `files`; its tip commit."""
    work = root / "work" / name
    work.mkdir(parents=True)
    git("init", "-q", "-b", branch, cwd=work)
    for path, text in files.items():
        (work / path).parent.mkdir(parents=True, exist_ok=True)
        (work / path).write_text(text)
    git("add", ".", cwd=work)
    git("commit", "-q", "-m", "c", cwd=work)
    bare = root / "remotes" / f"{name}.git"
    git("clone", "-q", "--bare", str(work), str(bare))
    return git("rev-parse", "HEAD", cwd=work)


@pytest.fixture()
def world(tmp_path, monkeypatch):
    """A pushed checkout whose deps.toml names two remotes, a site profile, a fake osmo."""
    gitconfig = tmp_path / "gitconfig"
    gitconfig.write_text(
        f'[user]\n\tname = t\n\temail = t@t\n[url "{tmp_path}/remotes/"]\n\tinsteadOf = {HOST}\n'
    )
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(gitconfig))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    tip = bare_repo(tmp_path, "dep-a", "develop", {"README": "a"})
    pinned = bare_repo(tmp_path, "dep-b", "main", {"README": "b"})

    text = (REPO_ROOT / "deps.toml").read_text()
    text = text[: text.index("\n[[repos]]\n") + 1] + (
        f'[[repos]]\nname = "dep-a"\nurl = "{HOST}dep-a.git"\nref = "develop"\nextras = []\n\n'
        f'[[repos]]\nname = "dep-b"\nurl = "{HOST}dep-b.git"\nref = "{pinned}"\nextras = []\n'
    )
    bare_repo(
        tmp_path,
        "dex",
        "main",
        {
            "deps.toml": text,
            "configs/train/r.yaml": "seed: 1\n",
            "src/x.py": "x = 1\n",
            "src/dextrah/osmo/entry.sh": "echo committed entry\n",
        },
    )
    checkout = tmp_path / "checkout"
    git("clone", "-q", f"{HOST}dex.git", str(checkout))

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "osmo").write_text(FAKE_OSMO)
    (bin_dir / "osmo").chmod(0o755)
    log = tmp_path / "osmo-log"
    log.mkdir()
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_OSMO_LOG", str(log))
    monkeypatch.setenv("FAKE_OSMO_CREDENTIALS", "wandb-auth pat")
    (tmp_path / "site.toml").write_text(PROFILE)
    image = deps_toml.loads(text)["image"]
    return dict(root=tmp_path, checkout=checkout, log=log, tip=tip, pinned=pinned, image=image)


def submission(world, **overrides):
    fields = dict(
        profile=load_profile(world["root"] / "site.toml"),
        checkout=world["checkout"],
        jobs=[Job(name="job", command="python -m dextrah.training.launch --local -- 'a b'")],
        num_gpus=4,
    )
    fields.update(overrides)
    return Submission(**fields)


def submitted(world):
    """Every fake osmo submission: (argv, files beside the spec, the spec)."""
    calls = []
    for call in sorted(world["log"].iterdir(), key=lambda p: int(p.name)):
        argv = (call / "argv").read_text().split("\n")[:-1]
        spec = yaml.safe_load((call / "spec.yaml").read_text())["workflow"]
        calls.append((argv, (call / "cwd").read_text().split(), spec))
    return calls


@pytest.mark.parametrize(
    "url, https",
    [
        ("https://git.example/dex/x.git", "https://git.example/dex/x.git"),
        ("ssh://git@git.example:12051/dex/x.git", "https://git.example/dex/x.git"),
        ("git@git.example:dex/x.git", "https://git.example/dex/x.git"),
        ("git@git.example:/dex/x.git", "https://git.example/dex/x.git"),
    ],
)
def test_the_job_fetches_over_https(url, https):
    assert job_url(url) == https


@pytest.mark.parametrize(
    "url", ["/srv/x.git", "file:///srv/x.git", "https://u:p@git.example/x.git"]
)
def test_a_url_the_job_cannot_fetch_is_refused(url):
    with pytest.raises(SubmitError):
        job_url(url)


def test_each_seed_gets_a_spec_with_the_pinned_code(world):
    assert submit(submission(world, seeds=2), dry_run=False) == 0
    calls = submitted(world)
    assert [spec["name"] for _, _, spec in calls] == ["job-seed_1", "job-seed_2"]
    head = git("rev-parse", "HEAD", cwd=world["checkout"])
    for argv, staged, spec in calls:
        assert argv[:3] == ["workflow", "submit", f"{spec['name']}.workflow.yaml"]
        assert argv[3:] == ["--pool", "pool-a", "--priority", "LOW"]
        assert "entry.sh" in staged
        [task] = spec["tasks"]
        env = task["environment"]
        assert task["image"] == world["image"]
        assert env["DEX_REPO_URL"] == f"{HOST}dex.git"
        assert env["DEX_COMMIT"] == head
        assert env["DEX_REPO_REFS"] == f"dep-a={world['tip']} dep-b={world['pinned']}"
        assert env["DEX_GIT_HOST"] == "git.example"
        assert task["credentials"] == {
            "wandb-auth": {"WANDB_API_KEY": "wandb_pass"},
            "pat": {"GIT_TOKEN": "token"},
        }
        assert spec["resources"]["default"] == {
            "gpu": 4,
            "cpu": 8,
            "memory": "64Gi",
            "storage": "100Gi",
        }


def test_a_dry_run_submits_nothing_and_shows_the_spec_once(world, capsys):
    jobs = [Job(name=f"p{i}", command="true") for i in range(3)]
    assert submit(submission(world, jobs=jobs), dry_run=True) == 0
    assert submitted(world) == []
    out = capsys.readouterr().out
    assert out.count("[dry-run] osmo workflow submit") == 3
    assert out.count("workflow:\n") == 1


def test_an_unpushed_head_is_refused(world):
    (world["checkout"] / "src" / "x.py").write_text("x = 2\n")
    git("commit", "-q", "-am", "local", cwd=world["checkout"])
    with pytest.raises(SubmitError, match="is on no branch of origin; push it first"):
        submit(submission(world), dry_run=True)


def test_uncommitted_edits_are_refused_unless_shipped_or_allowed(world, capsys):
    recipe = world["checkout"] / "configs" / "train" / "r.yaml"
    recipe.write_text("seed: 2\n")
    assert submit(submission(world, shipped=[recipe]), dry_run=True) == 0
    (world["checkout"] / "src" / "x.py").write_text("x = 3\n")
    with pytest.raises(SubmitError, match=r"uncommitted edits.*src/x.py.*--allow_dirty"):
        submit(submission(world, shipped=[recipe]), dry_run=True)
    assert submit(submission(world, shipped=[recipe], allow_dirty=True), dry_run=True) == 0
    assert "WARNING" in capsys.readouterr().out


def test_unregistered_credentials_are_refused_before_submitting(world, monkeypatch):
    monkeypatch.setenv("FAKE_OSMO_CREDENTIALS", "wandb-auth")
    with pytest.raises(SubmitError, match=r"credentials \['pat'\] are not registered"):
        submit(submission(world), dry_run=False)
    assert submitted(world) == []


def commit_and_push(world, path, text):
    (world["checkout"] / path).write_text(text)
    git("commit", "-q", "-am", "change", cwd=world["checkout"])
    git("push", "-q", "origin", "HEAD", cwd=world["checkout"])


def test_a_missing_branch_is_refused(world):
    text = (world["checkout"] / "deps.toml").read_text().replace('ref = "develop"', 'ref = "gone"')
    commit_and_push(world, "deps.toml", text)
    with pytest.raises(SubmitError, match="ref 'gone' names no branch of"):
        submit(submission(world), dry_run=True)


def test_the_job_is_provisioned_from_the_submitted_commit(world):
    deps_toml_path = world["checkout"] / "deps.toml"
    text = deps_toml_path.read_text().replace('ref = "develop"', 'ref = "gone"')
    deps_toml_path.write_text(
        text.replace(world["image"], f"registry.example/other:1@sha256:{'0' * 64}")
    )
    (world["checkout"] / "src" / "dextrah" / "osmo" / "entry.sh").write_text("echo local edit\n")
    assert submit(submission(world, allow_dirty=True), dry_run=False) == 0
    [(_, _, spec)] = submitted(world)
    assert spec["tasks"][0]["image"] == world["image"]
    env = spec["tasks"][0]["environment"]
    assert env["DEX_REPO_REFS"].startswith(f"dep-a={world['tip']} ")
    assert (world["log"] / "0" / "entry.sh").read_text() == "echo committed entry\n"


def test_a_delivered_file_named_like_a_spec_is_refused(world, tmp_path):
    clash = tmp_path / "job.workflow.yaml"
    clash.write_text("x: 1\n")
    with pytest.raises(SubmitError, match="have the names of workflow specs"):
        submit(submission(world, files=[clash]), dry_run=True)


def test_one_credential_can_carry_both_keys(world, monkeypatch):
    site = world["root"] / "site.toml"
    site.write_text(site.read_text().replace('name = "pat"', 'name = "wandb-auth"'))
    monkeypatch.setenv("FAKE_OSMO_CREDENTIALS", "wandb-auth")
    assert submit(submission(world), dry_run=False) == 0
    [(_, _, spec)] = submitted(world)
    assert spec["tasks"][0]["credentials"] == {
        "wandb-auth": {"WANDB_API_KEY": "wandb_pass", "GIT_TOKEN": "token"}
    }


def test_a_credential_mount_is_registered_and_written_as_files(world, monkeypatch):
    mounts = {"dex-assets": "/tmp/dex-assets-auth"}
    with pytest.raises(SubmitError, match=r"credentials \['dex-assets'\] are not registered"):
        submit(submission(world, credential_mounts=mounts), dry_run=False)
    monkeypatch.setenv("FAKE_OSMO_CREDENTIALS", "wandb-auth pat dex-assets")
    assert submit(submission(world, credential_mounts=mounts), dry_run=False) == 0
    [(_, _, spec)] = submitted(world)
    assert spec["tasks"][0]["credentials"] == {
        "wandb-auth": {"WANDB_API_KEY": "wandb_pass"},
        "pat": {"GIT_TOKEN": "token"},
        "dex-assets": "/tmp/dex-assets-auth",
    }


def test_a_credential_mount_naming_a_profile_credential_is_refused(world):
    with pytest.raises(SubmitError, match=r"credentials \['pat'\] are both the site profile's"):
        submit(submission(world, credential_mounts={"pat": "/tmp/pat"}), dry_run=True)


def test_a_remote_url_with_credentials_is_refused_without_printing_them():
    with pytest.raises(SubmitError) as error:
        job_url("https://oauth2:SECRETTOKEN@git.example/x.git")
    assert "SECRETTOKEN" not in str(error.value)
    assert "https://***@git.example/x.git" in str(error.value)


def test_the_log_line_masks_an_environment_prefix(world, capsys):
    command = "API_KEY=s3cret OTHER=1 python -m x API=kept"
    assert submit(submission(world, jobs=[Job(name="job", command=command)]), dry_run=True) == 0
    out = capsys.readouterr().out
    assert "[submit] job: API_KEY=*** OTHER=*** python -m x API=kept" in out


def test_one_output_takes_one_job(world):
    output = parse_link("swift://b/out/:dex/out", "--output")
    with pytest.raises(SubmitError, match="--output takes one job"):
        submit(submission(world, output=output, seeds=2), dry_run=True)


def test_delivered_files_are_staged_beside_the_spec(world, tmp_path):
    task = tmp_path / "task.py"
    task.write_text("print('ok')\n")
    assert submit(submission(world, files=[task]), dry_run=False) == 0
    [(_, staged, spec)] = submitted(world)
    assert "task.py" in staged
    assert {"localpath": "task.py", "path": "/tmp/task.py"} in spec["tasks"][0]["files"]


def test_the_entry_script_is_read_where_the_package_keeps_it():
    import dextrah.osmo.submit as module

    assert (REPO_ROOT / module.ENTRY_SH).resolve() == Path(module.__file__).with_name("entry.sh")


def test_the_log_line_shows_a_long_flag_value_by_its_length(world, capsys):
    blob = "A" * 200
    command = f"python -m x --recipe_b64={blob} --num_gpus 4"
    assert submit(submission(world, jobs=[Job(name="job", command=command)]), dry_run=True) == 0
    out = capsys.readouterr().out.splitlines()
    line = next(row for row in out if row.startswith("[submit]"))
    assert line == "[submit] job: python -m x --recipe_b64=<200 characters> --num_gpus 4"


def test_a_dry_run_shows_the_spec_without_the_commands_base64(world, capsys):
    command = "API_KEY=s3cret python -m x"
    assert submit(submission(world, jobs=[Job(name="job", command=command)]), dry_run=True) == 0
    out = capsys.readouterr().out
    assert "COMMAND_B64: <the command above>" in out
    assert base64.b64encode(command.encode()).decode() not in out


def test_a_deps_repo_the_job_cannot_clone_over_https_is_refused(world):
    text = (world["checkout"] / "deps.toml").read_text()
    commit_and_push(
        world,
        "deps.toml",
        text.replace(f'url = "{HOST}dep-a.git"', 'url = "ssh://git@git.example/dep-a.git"'),
    )
    with pytest.raises(SubmitError, match="dep-a: the job clones a plain https URL"):
        submit(submission(world), dry_run=True)


def test_a_deps_repo_url_carrying_credentials_is_refused(world):
    text = (world["checkout"] / "deps.toml").read_text()
    commit_and_push(
        world,
        "deps.toml",
        text.replace(
            f'url = "{HOST}dep-a.git"', 'url = "https://oauth2:T0K@git.example/dep-a.git"'
        ),
    )
    with pytest.raises(SubmitError, match="without credentials in it") as error:
        submit(submission(world), dry_run=True)
    assert "T0K" not in str(error.value)


def test_the_committed_entry_script_must_survive_jinja(world):
    commit_and_push(world, "src/dextrah/osmo/entry.sh", 'echo "${#x}"\n')
    with pytest.raises(SubmitError, match="entry.sh at .* holds a Jinja delimiter"):
        submit(submission(world), dry_run=True)


def test_a_given_dependency_commit_replaces_what_its_branch_names(world):
    other = "c" * 40
    submit(submission(world, dep_commits={"dep-a": other}), dry_run=False)
    [(_, _, spec)] = submitted(world)
    env = spec["tasks"][0]["environment"]
    assert env["DEX_REPO_REFS"] == f"dep-a={other} dep-b={world['pinned']}"


def test_a_given_commit_holds_for_a_repo_listed_after_a_resolved_branch(world):
    text = (world["checkout"] / "deps.toml").read_text()
    commit_and_push(world, "deps.toml", text.replace(f'ref = "{world["pinned"]}"', 'ref = "main"'))
    other = "c" * 40
    submit(submission(world, dep_commits={"dep-b": other}), dry_run=False)
    [(_, _, spec)] = submitted(world)
    env = spec["tasks"][0]["environment"]
    assert env["DEX_REPO_REFS"] == f"dep-a={world['tip']} dep-b={other}"


def test_jobs_joining_running_ones_must_pin_every_branch_they_track(world):
    with pytest.raises(SubmitError, match=r"repos \['dep-a'\] track branches"):
        submit(submission(world, require_dep_commits=True), dry_run=True)
    # dep-b names a commit in deps.toml already.
    joining = submission(world, require_dep_commits=True, dep_commits={"dep-a": world["tip"]})
    assert submit(joining, dry_run=True) == 0


@pytest.mark.parametrize(
    "commits, message",
    [
        ({"dep-c": "c" * 40}, r"--dep_commit names \['dep-c'\]; deps.toml lists"),
        ({"dep-a": "c" * 10}, "give the full 40-character commit"),
    ],
)
def test_a_wrong_dependency_commit_is_refused(world, commits, message):
    with pytest.raises(SubmitError, match=message):
        submit(submission(world, dep_commits=commits), dry_run=True)


@pytest.mark.parametrize("ref", ["release/*", "v1"])
def test_a_ref_that_names_no_single_branch_is_refused(world, ref):
    work = world["root"] / "work" / "dep-a"
    git("tag", "v1", cwd=work)
    git("push", "-q", str(world["root"] / "remotes" / "dep-a.git"), "v1", cwd=work)
    text = (
        (world["checkout"] / "deps.toml").read_text().replace('ref = "develop"', f'ref = "{ref}"')
    )
    commit_and_push(world, "deps.toml", text)
    with pytest.raises(
        SubmitError, match="names no branch of .*a ref is a branch name or a full commit"
    ):
        submit(submission(world), dry_run=True)


@pytest.mark.parametrize("name", ["résumé.yaml", 'trial "A".yaml', "back\\slash.yaml"])
def test_a_shipped_file_with_an_unusual_name_counts_as_shipped(world, name):
    recipe = world["checkout"] / "configs" / "train" / name
    recipe.write_text("seed: 1\n")
    git("add", str(recipe), cwd=world["checkout"])
    git("commit", "-q", "-m", "recipe", cwd=world["checkout"])
    git("push", "-q", "origin", "HEAD", cwd=world["checkout"])
    recipe.write_text("seed: 2\n")
    assert submit(submission(world, shipped=[recipe]), dry_run=True) == 0
