"""``package_file`` names package files from the package, never from the checkout."""

import os

import pytest

from dextrah.assets.paths import DEXTRAH_ROOT, package_file

BANK = "assets/reset_caches/rizon_workspace_ik3015_schema7_23040x72/reposing_reset_master.pt"


@pytest.mark.parametrize("layout", ["src", "pre-move"])
def test_package_file_resolves_either_layout_inside_the_package(layout: str) -> None:
    recorded = f"src/dextrah/{BANK}"
    if layout == "pre-move":
        recorded = recorded.removeprefix("src/")
    assert package_file(recorded) == os.path.join(DEXTRAH_ROOT, BANK)


@pytest.mark.parametrize(
    "path", ["configs/train/lift/rizon_sharpa_lift_teacher.yaml", "/abs/tasks.yaml"]
)
def test_package_file_leaves_other_paths_unchanged(path: str) -> None:
    assert package_file(path) == path


@pytest.mark.parametrize(
    "path", ["src/dextrah//etc/x.yaml", "src/dextrah/../../x.yaml", "dextrah/../x.yaml"]
)
def test_package_file_refuses_a_path_that_leaves_the_package(path: str) -> None:
    with pytest.raises(ValueError, match="names no file inside the package"):
        package_file(path)
