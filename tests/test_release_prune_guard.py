"""Keep the release's excluded paths and declarations absent, without simulator imports."""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path(__file__).with_name("release_prune_removed.txt")


def _entries() -> list[tuple[str, str]]:
    entries = []
    for line in MANIFEST.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        kind, target = line.split()
        if kind not in {"path", "symbol"}:
            raise ValueError(f"Unknown removal kind: {kind}")
        entries.append((kind, target))
    if not entries or len(entries) != len(set(entries)):
        raise ValueError("Removal manifest must be nonempty and contain no duplicates")
    return entries


@pytest.mark.parametrize(("kind", "target"), _entries())
def test_removed_component_stays_absent(kind: str, target: str) -> None:
    if kind == "path":
        assert not (ROOT / target).exists(), f"Removed path reappeared: {target}"
    elif kind == "symbol":
        module, qualified = target.split(":")
        path = ROOT / "src" / (module.replace(".", "/") + ".py")
        owner = ast.parse(path.read_text())
        parts = qualified.split(".")
        for part in parts[:-1]:
            matches = [
                node for node in owner.body if isinstance(node, ast.ClassDef) and node.name == part
            ]
            assert len(matches) == 1, f"Expected one retained owner: {target}"
            owner = matches[0]
        name = parts[-1]
        for node in ast.walk(owner):
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                assert node.name != name, f"Removed declaration reappeared: {target}"
            elif isinstance(node, ast.Name):
                assert node.id != name, f"Removed symbol still referenced: {target}:{node.lineno}"
            elif isinstance(node, ast.Attribute):
                assert node.attr != name, (
                    f"Removed attribute still referenced: {target}:{node.lineno}"
                )
            elif isinstance(node, ast.alias):
                assert node.name != name and node.asname != name, (
                    f"Removed import reappeared: {target}"
                )
    else:
        raise AssertionError(f"Unknown removal kind: {kind}")
