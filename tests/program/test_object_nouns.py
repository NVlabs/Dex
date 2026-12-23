"""Tests for the objects a language-conditioned clutter draws from: the table of their
nouns, each env's assignment and the instructions a run can give."""

from pathlib import Path

import pytest

from dextrah.assets.object_nouns import (
    OBJECT_NOUNS_FILE,
    assign_objects,
    grasp_instruction,
    instruction_vocabulary,
    load_object_nouns,
)

NOUNS = {"mug": "cup", "goblet": "cup", "horse": "horse", "bowl": "bowl", "cow": "cow"}


def test_the_table_is_read_in_file_order(tmp_path: Path) -> None:
    table = tmp_path / "nouns.yaml"
    table.write_text("mug: cup\n'104738': toy train\nhorse: horse\n")

    assert list(load_object_nouns(table).items()) == [
        ("mug", "cup"),
        ("104738", "toy train"),
        ("horse", "horse"),
    ]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("- mug\n- horse\n", "must map object names to nouns"),
        ("{}\n", "must map object names to nouns"),
        # An unquoted name of digits is a number, which names no folder of the tree.
        ("104738: toy train\n", "104738: 'toy train' is not a name and a noun"),
        ("mug: 3\n", "'mug': 3 is not a name and a noun"),
        ("mug: ''\n", "'mug': '' is not a name and a noun"),
        ("mug:\n  noun: cup\n", "is not a name and a noun"),
    ],
)
def test_a_table_that_is_not_names_to_nouns_is_refused(
    tmp_path: Path, text: str, message: str
) -> None:
    table = tmp_path / "nouns.yaml"
    table.write_text(text)

    with pytest.raises(ValueError, match=message):
        load_object_nouns(table)


def test_the_repository_table_holds_the_visual_dexterity_objects_and_primitives() -> None:
    nouns = load_object_nouns(OBJECT_NOUNS_FILE)

    assert len(nouns) == 79
    assert len(set(nouns.values())) == 68
    assert nouns["large_8_cuboid"] == "cube"
    assert nouns["104738"] == "toy train"
    # No noun is padded: an instruction spells it as the table does.
    assert all(noun == noun.strip() for noun in nouns.values())


def test_the_vocabulary_is_one_instruction_per_noun_sorted() -> None:
    assert grasp_instruction("cup") == "Pick up the cup."
    assert instruction_vocabulary(NOUNS) == (
        "Pick up the bowl.",
        "Pick up the cow.",
        "Pick up the cup.",
        "Pick up the horse.",
    )


def test_every_env_holds_objects_of_different_nouns() -> None:
    rows = assign_objects(NOUNS, num_envs=256, num_objects=3, seed=7)

    assert len(rows) == 256
    for row in rows:
        assert len(row) == 3
        # A noun names one object of the env, so an instruction names its target alone.
        assert len({NOUNS[name] for name in row}) == 3
    # Both objects called a cup are used, and an object is found in every slot.
    assert {name for row in rows for name in row} == set(NOUNS)
    assert all({row[slot] for row in rows} == set(NOUNS) for slot in range(3))


def test_the_assignment_follows_its_seed() -> None:
    rows = assign_objects(NOUNS, num_envs=64, num_objects=3, seed=7)

    assert assign_objects(NOUNS, num_envs=64, num_objects=3, seed=7) == rows
    assert assign_objects(NOUNS, num_envs=64, num_objects=3, seed=8) != rows


@pytest.mark.parametrize(
    ("num_envs", "num_objects", "message"),
    [
        (0, 3, "num_envs must be positive"),
        (4, 0, "num_objects must be positive"),
        # Five objects, but two of them share a noun.
        (4, 5, "5 objects per env need as many different nouns, got 4"),
    ],
)
def test_an_assignment_that_cannot_be_made_is_refused(
    num_envs: int, num_objects: int, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        assign_objects(NOUNS, num_envs=num_envs, num_objects=num_objects, seed=0)
