"""dextrah.osmo.workflow: the URL:PATH links, delivered files, and one job's workflow spec."""

import base64
import re
import subprocess
from pathlib import Path

import pytest
import yaml

from dextrah.osmo import SubmitError
from dextrah.osmo.workflow import (
    JobSpec,
    Link,
    check_exec_timeout,
    check_file,
    check_jinja_free,
    check_links,
    check_workflow_name,
    command_line,
    parse_link,
    render,
    shown_command,
)

ENTRY_SH = Path(__file__).resolve().parents[2] / "src" / "dextrah" / "osmo" / "entry.sh"


def link(value):
    return parse_link(value, "--mount")


@pytest.mark.parametrize(
    "value, url, path, destination",
    [
        (
            "swift://bucket/a/:dex/data",
            "swift://bucket/a/",
            "dex/data",
            "/root/dex_ws/dex/data",
        ),
        (
            "swift://host:9000/bucket/f.npz:/abs/f.npz",
            "swift://host:9000/bucket/f.npz",
            "/abs/f.npz",
            "/abs/f.npz",
        ),
        ("s3://b/x/:repo/./sub/", "s3://b/x/", "repo/./sub/", "/root/dex_ws/repo/sub"),
    ],
)
def test_a_link_splits_at_its_last_colon(value, url, path, destination):
    parsed = link(value)
    assert (parsed.url, parsed.path, parsed.destination) == (url, path, destination)
    assert str(parsed) == value


@pytest.mark.parametrize(
    "value, message",
    [
        ("swift://bucket/a/", "a URL alone has no destination"),
        ("swift://host:9000/bucket", "a URL alone has no destination"),
        ("swift://bucket/a/:", "the destination must be a path"),
        ("swift://bucket/a/://double", "the destination must be a path"),
        ("bucket/a/:dex/a", "the URL needs a scheme://"),
        ("swift://bucket/a/:x\ny", "must be URL:PATH"),
    ],
)
def test_a_malformed_link_is_refused(value, message):
    with pytest.raises(SubmitError, match=message):
        link(value)


def test_equal_or_nested_destinations_are_refused():
    a = link("swift://b/a/:dex/data")
    nested = link("swift://b/n/:/root/dex_ws/dex/data/inner")
    with pytest.raises(SubmitError, match="equal or nested"):
        check_links([a, nested], None)
    with pytest.raises(SubmitError, match="equal or nested"):
        check_links([a], parse_link("swift://b/out/:dex/data", "--output"))
    check_links([a, link("swift://b/c/:dex/other")], None)


@pytest.mark.parametrize("path", ["out/", "a/../b", "out/.", "./out", "a//b", "../out"])
def test_a_path_entry_sh_would_not_link_as_written_is_refused(path):
    with pytest.raises(SubmitError, match="must be normalized"):
        check_links([], parse_link(f"swift://b/out/:{path}", "--output"))
    with pytest.raises(SubmitError, match="must be normalized"):
        check_links([link(f"swift://b/in/:{path}")], None)


def test_a_stray_delimiter_is_reported_on_its_own_line():
    # In a mount URL, which renders after the environment and its {{workflow_id}} token.
    stray = Link(url="swift://b/{#x/", path="dex/a")
    with pytest.raises(SubmitError) as error:
        render(spec(mounts=(stray,)))
    assert "url: swift://b/{#x/" in str(error.value)


def test_a_delivered_file_exists_and_holds_no_jinja(tmp_path):
    good = tmp_path / "task.py"
    good.write_text("print('ok')\n")
    check_file(good)
    with pytest.raises(SubmitError, match="existing file"):
        check_file(tmp_path / "missing.py")
    braces = tmp_path / "run.sh"
    braces.write_text("echo ok\nn=${#a[@]}\n")
    with pytest.raises(SubmitError, match=r"run.sh:2 holds a Jinja delimiter"):
        check_file(braces)
    entry = tmp_path / "entry.sh"
    entry.write_text("echo\n")
    with pytest.raises(SubmitError, match="the job's own entry script"):
        check_file(entry)


@pytest.mark.parametrize("name", ["1abc", "a b", "a.b", ""])
def test_a_workflow_name_starts_with_a_letter(name):
    with pytest.raises(SubmitError, match="starts with a letter"):
        check_workflow_name(name)


@pytest.mark.parametrize("value", ["8", "8s", "0h", "1.5h", "3days"])
def test_an_exec_timeout_is_whole_days_hours_or_minutes(value):
    with pytest.raises(SubmitError, match="whole number"):
        check_exec_timeout(value)


def spec(**overrides):
    fields = dict(
        name="ka_teacher",
        image="registry/isaac-lab:3.0.0@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
        command="python -m dextrah.training.launch --local --num_gpus 4 -- 'a b'",
        num_gpus=4,
        cpu=60,
        memory="480Gi",
        storage="512Gi",
        repo_url="https://git.example/dex/dex.git",
        commit="c" * 40,
        repo_refs=f"fabrics-sim={'f' * 40} dex-rl={'d' * 40}",
        wandb_entity="team",
        credentials={"wandb-auth": {"WANDB_API_KEY": "wandb_pass"}},
        git_host=None,
    )
    fields.update(overrides)
    return JobSpec(**fields)


def decode(value):
    return base64.b64decode(value).decode()


def test_the_spec_carries_the_job():
    text = render(spec())
    workflow = yaml.safe_load(text)["workflow"]
    assert workflow["name"] == "ka_teacher"
    assert "timeout" not in workflow
    assert workflow["resources"] == {
        "default": {"gpu": 4, "cpu": 60, "memory": "480Gi", "storage": "512Gi"}
    }
    [task] = workflow["tasks"]
    assert (
        task["image"]
        == "registry/isaac-lab:3.0.0@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
    )
    assert task["args"] == ["/tmp/entry.sh"]
    assert task["credentials"] == {"wandb-auth": {"WANDB_API_KEY": "wandb_pass"}}
    assert task["files"] == [{"localpath": "entry.sh", "path": "/tmp/entry.sh"}]
    assert "inputs" not in task and "outputs" not in task
    env = task["environment"]
    assert decode(env["COMMAND_B64"]) == spec().command
    assert decode(env["COMMAND_SHOWN_B64"]) == shown_command(spec().command)
    assert (env["MOUNTS_B64"], env["OUTPUTS_B64"], env["DEX_GIT_HOST"]) == ("", "", "")
    assert env["DEX_REPO_URL"] == "https://git.example/dex/dex.git"
    assert env["DEX_COMMIT"] == "c" * 40
    assert env["DEX_REPO_REFS"] == spec().repo_refs
    assert env["DEX_IMAGE"] == task["image"]
    assert env["WANDB_ENTITY"] == "team"
    assert env["OSMO_WORKFLOW_ID"] == "{{workflow_id}}"
    assert (env["DEX_WORKSPACE_ROOT"], env["DEX_INPUT_ROOT"]) == (
        "/root/dex_ws",
        "/osmo/data/input",
    )
    assert all(isinstance(value, str) for value in env.values())


def test_entry_sh_reads_only_variables_the_spec_sets():
    # The job's variables are spelled in two languages: every one entry.sh names (but the store
    # it makes itself) is one render() writes, so a rename on either side fails here.
    names = set(
        re.findall(
            r"\b((?:DEX|COMMAND|MOUNTS|OUTPUTS|OSMO_WORKFLOW)_[A-Z0-9_]*)", ENTRY_SH.read_text()
        )
    )
    names.discard("DEX_GIT_STORE")
    environment = yaml.safe_load(render(spec()))["workflow"]["tasks"][0]["environment"]
    assert "DEX_REPO_REFS" in names
    assert sorted(names - set(environment)) == []


def test_mounts_output_files_and_timeout_render_their_blocks():
    mounts = (link("swift://b/a/:dex/a"), link("swift://b/f.npz:/abs/f.npz"))
    output = parse_link("swift://b/out/:dex/out", "--output")
    workflow = yaml.safe_load(
        render(
            spec(
                mounts=mounts,
                output=output,
                files=("task.py",),
                exec_timeout="3d",
                credentials={
                    "wandb-auth": {"WANDB_API_KEY": "wandb_pass"},
                    "git-token": {"GIT_TOKEN": "git-token"},
                },
                git_host="git.example",
            )
        )
    )["workflow"]
    assert workflow["timeout"] == {"exec_timeout": "3d"}
    [task] = workflow["tasks"]
    assert task["inputs"] == [{"url": "swift://b/a/"}, {"url": "swift://b/f.npz"}]
    assert task["outputs"] == [{"url": "swift://b/out/"}]
    assert task["args"] == ["/tmp/entry.sh", "{{output}}"]
    assert task["files"][1] == {"localpath": "task.py", "path": "/tmp/task.py"}
    assert task["credentials"]["git-token"] == {"GIT_TOKEN": "git-token"}
    env = task["environment"]
    assert decode(env["MOUNTS_B64"]).splitlines() == [str(m) for m in mounts]
    assert decode(env["OUTPUTS_B64"]) == str(output)
    assert env["DEX_GIT_HOST"] == "git.example"


def test_a_value_osmo_would_render_through_jinja_is_refused():
    with pytest.raises(SubmitError, match="Jinja delimiter OSMO would render"):
        render(spec(mounts=(Link(url="swift://b/{{x}}/", path="dex/a"),)))


def test_a_leading_assignment_stays_an_assignment():
    line = command_line(["API_KEY=two words", "B=1", "python", "-c", "x = 'a b'", "C=kept"])
    assert line.startswith("API_KEY='two words' B=1 python ")
    # Evaluated as the job does, the assignment reaches the command's environment.
    out = subprocess.run(
        ["bash", "-c", 'eval "$0"', command_line(["API_KEY=two words", "printenv", "API_KEY"])],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert out == "two words\n"


def test_eval_of_the_command_line_runs_no_text_of_any_token(tmp_path):
    marker = tmp_path / "ran"
    touch = f"touch {marker}"

    def evaluated(argv: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", "-c", 'eval "$0"', command_line(argv)], capture_output=True, text=True
        )

    words = [f"B;{touch}=1", f"$({touch})=1", f"`{touch}`", f"C=$({touch})"]
    run = evaluated([f"A=$({touch})", "printf", "%s|", *words])
    assert run.stdout == "".join(f"{word}|" for word in words)
    # A leading token that is not identifier=value is quoted whole: a command name, not code.
    for leading in words[:2]:
        assert evaluated([leading, "true"]).returncode == 127
    assert not marker.exists()


def test_the_shown_command_masks_assignments_and_shortens_long_values():
    command = command_line(["API_KEY=s3cret value", "python", f"--recipe_b64={'Q' * 200}", "A=b"])
    assert shown_command(command) == "API_KEY=*** python --recipe_b64=<200 characters> A=b"


def test_the_entry_script_survives_osmos_jinja_rendering():
    text = ENTRY_SH.read_text()
    check_jinja_free(text, "entry.sh")
    jinja2 = pytest.importorskip("jinja2")
    assert jinja2.Environment().from_string(text).render().strip() == text.strip()
