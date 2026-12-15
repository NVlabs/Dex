"""Ordinary unit tests read only the library trees from the published asset store, and need no
store access once those are cached."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from dextrah.assets.tree_paths import tree_file
from dextrah.assets.trees import AssetPinError, bind_trees
from tests.conftest import stand_in_run_tree_pins

from .conftest import BC_TASK


def test_asset_free_unit_tests_run_offline_on_the_cached_library_trees(tmp_path: Path) -> None:
    # This session's conftest has bound, so cached, the library trees; nothing else may fetch.
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests/test_adr_ranges.py",
            "-q",
            "-p",
            "no:cacheprovider",
        ],
        cwd=Path(__file__).resolve().parents[2],
        env={
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "HF_HUB_OFFLINE": "1",
            "HF_TOKEN": "",
            "HF_TOKEN_PATH": str(tmp_path / "no-token"),
        },
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_explicit_stand_ins_do_not_supply_payload_or_undeclared_trees() -> None:
    pins = stand_in_run_tree_pins(BC_TASK, {})
    bind_trees(pins, pinned_by="mocked entry-point test")
    with pytest.raises(FileNotFoundError):
        tree_file("scene", "USD/table.usd").read_bytes()
    with pytest.raises(AssetPinError, match="undeclared is not bound"):
        tree_file("undeclared", "USD/table.usd")
