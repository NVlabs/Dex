"""deps.toml, read by src/dextrah/deps.py, pins what dextrah runs on beyond this repository. The
README's install commands spell its values out literally; these tests hold each copy equal to it."""

import subprocess
from pathlib import Path

import pytest

from dextrah import deps

REPO_ROOT = Path(__file__).resolve().parents[1]
DEPS_TEXT = (REPO_ROOT / "deps.toml").read_text()
DEPS = deps.loads(DEPS_TEXT)
DEPS_PY = REPO_ROOT / "src" / "dextrah" / "deps.py"


def readme_installation() -> str:
    readme = (REPO_ROOT / "README.md").read_text()
    start = readme.index("\n## Installation\n")
    return readme[start : readme.index("\n## ", start + 1)]


def test_the_repository_deps_file_loads():
    assert deps.load(REPO_ROOT / "deps.toml") == DEPS


def test_isaaclab_checkout_tag_keeps_its_full_commit_identity() -> None:
    lab = DEPS["isaaclab"]
    assert lab["tag"] == "v3.0.0"
    assert lab["commit"] == "e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4"
    assert f"checkout --detach {lab['tag']}\n" in readme_installation()


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (
            "[isaacsim]\nrequirement = ",
            "[isaacsim]\nrequirements = ",
            "deps.toml has no isaacsim.requirement",
        ),
        (
            f'commit = "{DEPS["isaaclab"]["commit"]}"',
            'commit = "1e520e9d"',
            "must be a full commit hash",
        ),
        ('name = "dex-rl"', f'name = "{DEPS["repos"][0]["name"]}"', "names a repo twice"),
        ('tag = "v3.0.0"', 'tag = ""', "isaaclab.tag must be a non-empty string"),
        ('tag = "v3.0.0"', 'tag = "--detach"', "isaaclab.tag '--detach' may not start"),
        (f'python = "{DEPS["python"]}"', 'python = "3.12.1"', "major.minor version"),
        ('name = "dex-rl"', 'name = "../dex-rl"', "is not a directory name"),
        ('"wandb>=0.29,<0.30"', '"--index-url=https://elsewhere"', "pins '--index-url"),
        ('"wandb>=0.29,<0.30"', '">=1"', "must start with the name of what it pins"),
        ('"wandb>=0.29,<0.30"', '"(>=1)"', "must start with the name of what it pins"),
        ('"wandb>=0.29,<0.30"', '"./wandb"', "must start with the name of what it pins"),
        (
            '"wandb>=0.29,<0.30"',
            '"git+https://x/wandb"',
            "must start with the name of what it pins",
        ),
        ('extras = ["ov[ovrtx]"]', 'extras = "ov[ovrtx]"', "isaaclab.extras must be a list"),
        (f'python = "{DEPS["python"]}"', "python = 3.12", "python must be a non-empty string"),
        (
            'url = "https://github.com/NVlabs/DexRL.git"',
            'url = "--upload-pack=x"',
            "may not start with '-'",
        ),
        ('python = "', 'patches = ["x.patch"]\npython = "', "that deps.py does not know"),
        ("@sha256:", ":", "image must be repository:tag@sha256:"),
        ("@sha256:", "@sha256:0", "image must be repository:tag@sha256:"),
        (":3.0.0@", "@", "image must be repository:tag@sha256:"),
    ],
)
def test_a_wrong_deps_file_is_refused_naming_what_is_wrong(old, new, message):
    assert DEPS_TEXT.count(old) == 1
    with pytest.raises(deps.DepsError) as error:
        deps.loads(DEPS_TEXT.replace(old, new))
    assert message in str(error.value)


@pytest.mark.parametrize(
    ("pin", "name"),
    [
        ("wandb>=0.29,<0.30", "wandb"),
        ("setuptools>=64,<80", "setuptools"),
        ("ov[ovrtx]", "ov"),
        ("setuptools(>=64,<80)", "setuptools"),
        ("pkg @ https://x/pkg.whl", "pkg"),
        ("pkg@https://x/pkg.whl", "pkg"),
    ],
)
def test_a_pin_names_its_distribution(pin, name):
    assert deps.pin_name(pin) == name


def test_the_shell_assignments_hold_the_values_word_for_word():
    deps_file = DEPS_TEXT.replace(
        '"wandb>=0.29,<0.30"', "\"wandb>=0.29,<0.30 ; python_version>'3'\""
    )
    script = (
        f"{deps.shell_assignments(deps.loads(deps_file))}\n"
        'printf "%s\\n" "$DRIVER_MIN" "${PINS[@]}" "${REPO_NAMES[@]}" "${REPO_URLS[@]}"'
    )
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True)
    assert out.stdout.splitlines() == [
        DEPS["nvidia_driver_min"],
        "setuptools>=64,<80",
        "wandb>=0.29,<0.30 ; python_version>'3'",
        *(repo["name"] for repo in DEPS["repos"]),
        *(repo["url"] for repo in DEPS["repos"]),
    ]


def test_deps_py_prints_the_shell_assignments_of_its_file():
    out = subprocess.run(
        ["python3", "-I", str(DEPS_PY), "shell", str(REPO_ROOT / "deps.toml")],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert out == deps.shell_assignments(DEPS) + "\n"


@pytest.mark.parametrize("text", [None, "python = \n"])
def test_deps_py_reports_a_missing_or_broken_file_without_a_traceback(tmp_path, text):
    path = tmp_path / "deps.toml"
    if text is not None:
        path.write_text(text)
    proc = subprocess.run(
        ["python3", "-I", str(DEPS_PY), "shell", str(path)], capture_output=True, text=True
    )
    assert proc.returncode == 1
    assert proc.stderr.startswith(f"deps.py: {path}: ")
    assert "Traceback" not in proc.stderr


SIM, LAB = DEPS["isaacsim"], DEPS["isaaclab"]
# (file, deps.toml key, the text that file spells it as).
SPELLED = [
    ("README.md", "python", f"uv venv --python {DEPS['python']} "),
    ("README.md", "image", f"    {DEPS['image']}\n"),
    ("README.md", "isaacsim.requirement", f'uv pip install "{SIM["requirement"]}"'),
    ("README.md", "isaacsim.index", f"--extra-index-url {SIM['index']} "),
    ("README.md", "isaaclab.url", f"git clone {LAB['url']} IsaacLab\n"),
    ("README.md", "isaaclab.tag", f"checkout --detach {LAB['tag']}\n"),
    ("README.md", "isaaclab.install", f"./isaaclab.sh -i '{LAB['install']}'"),
    *(("README.md", "isaaclab.extras", f"./isaaclab.sh -i '{extra}'") for extra in LAB["extras"]),
    *(
        (
            "README.md",
            "repos",
            f"git clone -b {repo['ref']} {repo['url']} {repo['name']}\n",
        )
        for repo in DEPS["repos"]
    ),
]


@pytest.mark.parametrize(("path", "key", "spelled"), SPELLED)
def test_each_spelled_out_copy_equals_deps_toml(path, key, spelled):
    text = readme_installation() if path == "README.md" else (REPO_ROOT / path).read_text()
    assert spelled in text, f"{path} does not spell deps.toml {key} as {spelled!r}"


def test_the_readme_installs_the_repositories_and_the_pins_in_one_command():
    # The pins resolve with the repositories, not after them.
    command = [line for line in readme_installation().splitlines() if '-e ".[dev]"' in line]
    assert len(command) == 1, command
    for repo in DEPS["repos"]:
        assert f"-e ../{repo['name']} " in command[0], repo["name"]
    for pin in DEPS["pins"]:
        assert f'"{pin}"' in command[0], pin
