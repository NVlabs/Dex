"""A launcher refuses to start unless ``dextrah`` comes from a checkout's ``src/`` and the launch
runs from that checkout or outside any: ``python -m`` from another checkout imports the installed
one, whose recipes and configs the launch would then read (``dextrah.checkout``)."""

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import dextrah
from dextrah.checkout import check_dex_tensors_beside_dextrah, check_launch_checkout
from tests.checkout_env import REPO_ROOT, checkout_env


def _checkout(root: Path) -> Path:
    """``root`` laid out as a dex checkout: the package under ``src/``."""
    (root / "src" / "dextrah").mkdir(parents=True)
    (root / "src" / "dextrah" / "__init__.py").touch()
    return root


def test_another_checkout_is_refused_naming_both_and_the_fix(tmp_path: Path) -> None:
    other = _checkout(tmp_path / "worktree")
    with pytest.raises(SystemExit) as refused:
        check_launch_checkout(other)
    message = str(refused.value)
    assert str(other.resolve()) in message
    assert str(REPO_ROOT) in message
    assert f"PYTHONPATH={other.resolve() / 'src'}" in message


def test_the_imported_checkout_and_directories_outside_any_checkout_launch(tmp_path: Path) -> None:
    # A launch submits from the checkout it imports, and an OSMO job runs from the
    # workspace root (/root/dex_ws).
    link = tmp_path / "link"
    link.symlink_to(REPO_ROOT)
    tools = tmp_path / "tools"
    tools.mkdir()
    for cwd in (REPO_ROOT, link, tools, tmp_path):
        check_launch_checkout(cwd)


def test_a_launch_needs_dextrah_from_a_checkouts_src(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A wheel install: no checkout, so no recipes or configs to resolve against.
    installed = tmp_path / "site-packages" / "dextrah"
    installed.mkdir(parents=True)
    monkeypatch.setattr(dextrah, "__file__", str(installed / "__init__.py"))
    with pytest.raises(SystemExit, match="needs a source checkout"):
        check_launch_checkout(tmp_path)


@pytest.mark.parametrize("module", ["dextrah.training.launch", "dextrah.deployment.launch"])
def test_python_m_refuses_another_checkout_and_runs_from_its_own(
    module: str, tmp_path: Path
) -> None:
    environment = checkout_env()

    def launch_help(cwd: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", module, "--help"],
            cwd=cwd,
            env=environment,
            capture_output=True,
            text=True,
            timeout=120,
        )

    refused = launch_help(_checkout(tmp_path))
    assert refused.returncode == 1, refused.stdout
    assert f"PYTHONPATH={tmp_path.resolve() / 'src'}" in refused.stderr, refused.stderr
    ran = launch_help(REPO_ROOT)
    assert ran.returncode == 0, ran.stderr


def test_dex_tensors_from_the_checkout_passes() -> None:
    check_dex_tensors_beside_dextrah()


def test_dex_tensors_missing_is_named_not_blamed_on_a_shadow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    with pytest.raises(ImportError, match="dex_tensors is not importable as a package; it ships"):
        check_dex_tensors_beside_dextrah()


def _shadow_env(tmp_path: Path) -> dict[str, str]:
    """``checkout_env()`` with another copy of ``dex_tensors`` ahead of this checkout's: what a
    robot image's PYTHONPATH naming a separate dex-tensors checkout does."""
    shadow = tmp_path / "dex-tensors"
    shutil.copytree(REPO_ROOT / "src" / "dex_tensors", shadow / "dex_tensors")
    environment = checkout_env()
    environment["PYTHONPATH"] = f"{shadow}:{environment['PYTHONPATH']}"
    return environment


@pytest.mark.parametrize(
    "command",
    [
        # The check itself: `import dextrah` refuses the copy.
        ["-c", "import dextrah"],
        # Each launch kind reaches `import dextrah` by its own route, and each must refuse
        # the copy: a `-m` launcher, a training script run by path, a robot main, and the standalone
        # simulator processes.
        ["-m", "dextrah.deployment.launch", "--help"],
        ["scripts/rl/train.py", "--help"],
        ["-m", "dextrah.deployment.play_robot", "--help"],
        ["-m", "dextrah.deployment.program.sim_worker", "--help"],
    ],
)
def test_another_dex_tensors_first_on_the_path_is_refused(
    command: list[str], tmp_path: Path
) -> None:
    refused = subprocess.run(
        [sys.executable, *command],
        cwd=REPO_ROOT,
        env=_shadow_env(tmp_path),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert refused.returncode == 1, refused.stdout
    shadow = (tmp_path / "dex-tensors" / "dex_tensors" / "__init__.py").resolve()
    assert f"dex_tensors is imported from {shadow}" in refused.stderr, refused.stderr
    assert str(REPO_ROOT / "src" / "dex_tensors") in refused.stderr


def test_dex_tensors_installed_next_to_dextrah_passes(tmp_path: Path) -> None:
    # A non-editable install: both packages are siblings in site-packages, with no checkout. The
    # check runs through `import dextrah`, where every process meets it; the package __init__
    # imports nothing else of the package, so those two files are the whole of it. -I keeps this
    # repo's PYTHONPATH from supplying a second copy.
    site = tmp_path / "site-packages"
    (site / "dextrah").mkdir(parents=True)
    for name in ("__init__.py", "checkout.py"):
        shutil.copy(REPO_ROOT / "src" / "dextrah" / name, site / "dextrah" / name)
    shutil.copytree(REPO_ROOT / "src" / "dex_tensors", site / "dex_tensors")
    check = f"import sys; sys.path.insert(0, {str(site)!r}); import dextrah"
    installed = subprocess.run(
        [sys.executable, "-I", "-c", check], capture_output=True, text=True, timeout=120
    )
    assert installed.returncode == 0, installed.stderr
