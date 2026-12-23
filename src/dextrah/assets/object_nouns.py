"""The objects a language-conditioned clutter draws from, and what an instruction calls them.

``object_nouns.yaml`` gives the noun of each object by its name in the Visual Dexterity
tree. A task gives every env a few objects of different nouns, so that a noun names one of
them, and tells the policy which to pick by that noun.
"""

from __future__ import annotations

import random
from pathlib import Path

import yaml

from dextrah.assets.tree_paths import VISDEX_OBJECTS_TREE, tree_file

OBJECT_NOUNS_FILE = Path(__file__).resolve().parent / "object_nouns.yaml"


def load_object_nouns(path: Path) -> dict[str, str]:
    """Each object's noun by its name, in file order.

    Raises:
        ValueError: The file is not a mapping from names to nouns, all non-empty strings.
    """
    nouns = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(nouns, dict) or not nouns:
        raise ValueError(f"{path} must map object names to nouns.")
    for name, noun in nouns.items():
        # YAML reads an unquoted name of digits as a number.
        if not isinstance(name, str) or not isinstance(noun, str) or not name or not noun:
            raise ValueError(f"{path}: {name!r}: {noun!r} is not a name and a noun, both strings.")
    return nouns


def object_usd_file(name: str) -> str:
    """The local USD file of object ``name``, in the Visual Dexterity tree the process bound.

    Raises:
        AssetBindingError: The entry point did not bind the tree.
    """
    return str(tree_file(VISDEX_OBJECTS_TREE, f"USD/{name}/{name}.usd"))


def grasp_instruction(noun: str) -> str:
    """The instruction to pick up the object called ``noun``."""
    return f"Pick up the {noun}."


def instruction_vocabulary(nouns: dict[str, str]) -> tuple[str, ...]:
    """Every instruction a run over the objects of ``nouns`` can give, sorted."""
    return tuple(sorted({grasp_instruction(noun) for noun in nouns.values()}))


def assign_objects(
    nouns: dict[str, str], *, num_envs: int, num_objects: int, seed: int
) -> tuple[tuple[str, ...], ...]:
    """Give every env ``num_objects`` objects of different nouns.

    Args:
        nouns: Each object's noun by its name.
        num_envs: How many envs to assign.
        num_objects: Objects per env.
        seed: The assignment's seed.

    Returns:
        Each env's object names, shape (num_envs, num_objects).

    Raises:
        ValueError: A count is not positive, or ``nouns`` holds fewer than ``num_objects``
            different nouns.
    """
    if num_envs <= 0:
        raise ValueError(f"num_envs must be positive, got {num_envs}.")
    if num_objects <= 0:
        raise ValueError(f"num_objects must be positive, got {num_objects}.")
    names_by_noun: dict[str, list[str]] = {}
    for name, noun in nouns.items():
        names_by_noun.setdefault(noun, []).append(name)
    if len(names_by_noun) < num_objects:
        raise ValueError(
            f"{num_objects} objects per env need as many different nouns, got {len(names_by_noun)}."
        )
    generator = random.Random(seed)
    rows: list[tuple[str, ...]] = []
    for _ in range(num_envs):
        drawn = generator.sample(list(names_by_noun), num_objects)
        rows.append(tuple(generator.choice(names_by_noun[noun]) for noun in drawn))
    return tuple(rows)
