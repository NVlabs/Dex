"""Resolve the unique recipe names used by test pin tables."""

from pathlib import Path

from dextrah.training.launch import RECIPE_DIR


def recipe_path(name: str) -> Path:
    """Find one committed recipe by stem or filename, rejecting missing/ambiguous names."""
    matches = sorted(RECIPE_DIR.rglob(f"{name.removesuffix('.yaml')}.yaml"))
    if len(matches) != 1:
        raise ValueError(f"expected one recipe for {name!r}, found {matches}")
    return matches[0]
