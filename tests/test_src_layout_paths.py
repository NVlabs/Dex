"""Pytest imports the checkout under test."""

from dextrah.checkout import checkout_root
from tests.checkout_env import REPO_ROOT


def test_pytest_imports_the_tree_under_test() -> None:
    assert checkout_root() == REPO_ROOT
