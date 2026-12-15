"""Exercise the install script on stock source fixtures, without Isaac Sim or a GPU."""

import hashlib
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / "tests/fixtures/isaac_patches"


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


@dataclass
class Installation:
    root: Path
    site: Path
    cache: Path
    script: Path

    def run(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(self.script), *args],
            cwd=self.root,
            env={
                **os.environ,
                "PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}",
                "VIRTUAL_ENV": str(self.root / "venv"),
                "PYTHONPATH": str(self.site),
                "STAND_IN_CACHE": str(self.cache),
            },
            capture_output=True,
            text=True,
            check=False,
        )

    def contents(self) -> dict[str, bytes]:
        return {str(path): path.read_bytes() for path in (self.site / "warp/native").glob("*.h")}


@pytest.fixture
def installation(tmp_path: Path) -> Installation:
    root = tmp_path / "install with spaces"
    site = root / "site"
    shutil.copytree(FIXTURES / "warp_1.17.0", site / "warp/native")
    (site / "warp/__init__.py").write_text(
        "import os\nfrom pathlib import Path\n"
        "class config:\n    quiet = False\n    kernel_cache_dir = None\n"
        "def init():\n"
        "    config.kernel_cache_dir = os.environ['STAND_IN_CACHE']\n"
        "    Path(config.kernel_cache_dir).mkdir(parents=True, exist_ok=True)\n"
    )
    metadata = site / "warp_lang-1.17.0.dist-info/METADATA"
    metadata.parent.mkdir()
    metadata.write_text("Metadata-Version: 2.1\nName: warp-lang\nVersion: 1.17.0\n")
    cache = root / "cache"
    for path in ("wp_root/module.cubin", "warpcache_0/wp_child/module.cubin", "lto/keep"):
        target = cache / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("compiled")
    shutil.copytree(REPO / "patches", root / "dex/patches")
    scripts = root / "dex/scripts"
    scripts.mkdir()
    script = scripts / "apply_isaac_patches.sh"
    shutil.copyfile(REPO / "scripts/apply_isaac_patches.sh", script)
    shutil.copyfile(REPO / "scripts/clear_warp_cache.py", scripts / "clear_warp_cache.py")
    return Installation(root, site, cache, script)


def test_applies_all_patches_then_rerun_writes_nothing(installation: Installation) -> None:
    before = installation.contents()
    result = installation.run()
    assert result.returncode == 0, result.stderr
    after = installation.contents()
    assert all(after[path] != content for path, content in before.items())
    for header, expected in {
        "tile_bvh.h": "5cf26732f1a576f87aa7094049c2213ed503aabd32ad6e3944a8791e9281ca68",
        "tile_mesh.h": "0b082ad50f7f7481b8e64bb1f63b450b8c6cbc8865fa67ba32fd3102be1caeb9",
    }.items():
        assert (
            hashlib.sha256((installation.site / "warp/native" / header).read_bytes()).hexdigest()
            == expected
        )
    assert not (installation.cache / "wp_root").exists()
    assert not (installation.cache / "warpcache_0/wp_child").exists()
    assert (installation.cache / "lto/keep").read_text() == "compiled"
    mtimes = {path: Path(path).stat().st_mtime_ns for path in after}
    # New kernels compiled against patched headers must survive a repeated install.
    rebuilt = installation.cache / "wp_rebuilt"
    rebuilt.mkdir()
    result = installation.run()
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("already applied") == 1
    assert installation.contents() == after
    assert {path: Path(path).stat().st_mtime_ns for path in after} == mtimes
    assert rebuilt.is_dir()


def test_wrong_warp_version_refuses_before_any_write(installation: Installation) -> None:
    metadata = installation.site / "warp_lang-1.17.0.dist-info/METADATA"
    metadata.write_text(metadata.read_text().replace("1.17.0", "1.18.0"))
    before = installation.contents()
    result = installation.run()
    assert result.returncode != 0
    assert "warp-lang version" in result.stderr
    assert installation.contents() == before


def test_changed_patch_context_is_refused_without_changing_that_patch(
    installation: Installation,
) -> None:
    target = installation.site / "warp/native/tile_mesh.h"
    target.write_text("unrecognized source\n")
    result = installation.run()
    assert result.returncode != 0
    assert "does not apply" in result.stderr
    assert target.read_text() == "unrecognized source\n"
    assert (installation.site / "warp/native/tile_bvh.h").read_bytes() == (
        FIXTURES / "warp_1.17.0/tile_bvh.h"
    ).read_bytes()
    assert (installation.cache / "wp_root").is_dir()


def test_an_argument_is_refused_before_any_write(installation: Installation) -> None:
    before = installation.contents()
    result = installation.run("../IsaacLab")
    assert result.returncode == 2
    assert "Usage:" in result.stderr
    assert installation.contents() == before
    assert (installation.cache / "wp_root").is_dir()


@pytest.mark.parametrize("git_root", ["root", "site"])
def test_enclosing_repo_does_not_redirect_warp_patch(
    installation: Installation, git_root: str
) -> None:
    root = installation.root if git_root == "root" else installation.site
    git(root, "init", "-q")
    before = installation.contents()
    result = installation.run()
    assert result.returncode == 0, result.stderr
    assert all(installation.contents()[path] != body for path, body in before.items())


def test_cache_failure_leaves_warp_headers_stock(installation: Installation) -> None:
    shutil.rmtree(installation.cache)
    installation.cache.write_text("not a directory")
    result = installation.run()
    assert result.returncode != 0
    for header in ("tile_bvh.h", "tile_mesh.h"):
        assert (installation.site / "warp/native" / header).read_bytes() == (
            FIXTURES / "warp_1.17.0" / header
        ).read_bytes()


def test_linked_cache_is_refused_without_deleting_external_files(
    installation: Installation,
) -> None:
    outside = installation.root / "external"
    outside.mkdir()
    (outside / "wp_keep").mkdir()
    (installation.cache / "warpcache_link").symlink_to(outside, target_is_directory=True)
    result = installation.run()
    assert result.returncode != 0
    assert "links" in result.stderr
    assert (outside / "wp_keep").is_dir()
    assert (installation.cache / "wp_root").is_dir()


def test_linked_cache_root_is_refused_without_deleting_external_files(
    installation: Installation,
) -> None:
    outside = installation.root / "external"
    installation.cache.rename(outside)
    installation.cache.symlink_to(outside, target_is_directory=True)
    result = installation.run()
    assert result.returncode != 0
    assert "cache root is a link" in result.stderr
    assert (outside / "wp_root/module.cubin").read_text() == "compiled"
    for header in ("tile_bvh.h", "tile_mesh.h"):
        assert (installation.site / "warp/native" / header).read_bytes() == (
            FIXTURES / "warp_1.17.0" / header
        ).read_bytes()
