import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from dextrah.training import wandb_utils


def _run(run_id="run-id", name="run-name"):
    return SimpleNamespace(id=run_id, name=name, config={"seed": 42})


def test_id_run_path_resolves_run_and_writes_cache_metadata(monkeypatch, tmp_path):
    run = _run()
    api = Mock()
    api.run.return_value = run
    api_constructor = Mock(return_value=api)
    monkeypatch.setattr(wandb_utils.wandb, "Api", api_constructor)
    monkeypatch.chdir(tmp_path)

    handler = wandb_utils.WandbApiHandler("id:entity/project/runs/run-id")

    assert handler.run is run
    assert handler.save_dir == "wandb_downloads/run-id"
    api_constructor.assert_called_once_with()
    api.run.assert_called_once_with("entity/project/runs/run-id")
    assert (tmp_path / handler.save_dir / ".run_name").read_text() == "run-name"


def test_name_run_path_resolves_exact_matching_run(monkeypatch, tmp_path):
    run = _run()
    run_info = SimpleNamespace(id="run-id", name="run-name")
    api = Mock()
    api.runs.return_value = [run_info]
    api.run.return_value = run
    monkeypatch.setattr(wandb_utils.wandb, "Api", Mock(return_value=api))
    monkeypatch.chdir(tmp_path)

    handler = wandb_utils.WandbApiHandler("name:entity/project/run.prefix")

    assert handler.run is run
    api.runs.assert_called_once_with(
        "entity/project",
        filters={"display_name": {"$regex": r"^run\.prefix"}},
    )
    api.run.assert_called_once_with("entity/project/run-id")


def test_name_run_path_with_no_match_names_the_path(monkeypatch, tmp_path):
    """The prefix matched nothing, so there is no run to fall back to."""
    api = Mock()
    api.runs.return_value = []
    monkeypatch.setattr(wandb_utils.wandb, "Api", Mock(return_value=api))
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError, match="not found"):
        wandb_utils.WandbApiHandler("name:entity/project/absent.prefix")

    api.run.assert_not_called()


def test_name_run_path_prefers_the_exactly_named_run(monkeypatch, tmp_path):
    """A run whose name extends the requested one (a derived run published as
    ``<source>-dex_rl``) also matches the prefix; the exact name is the one
    asked for and must win."""
    run = _run(run_id="src")
    api = Mock()
    api.runs.return_value = [
        SimpleNamespace(id="src", name="run-name"),
        SimpleNamespace(id="derived", name="run-name-dex_rl"),
    ]
    api.run.return_value = run
    monkeypatch.setattr(wandb_utils.wandb, "Api", Mock(return_value=api))
    monkeypatch.chdir(tmp_path)

    handler = wandb_utils.WandbApiHandler("name:entity/project/run-name")

    assert handler.run is run
    api.run.assert_called_once_with("entity/project/src")


def test_name_run_path_with_several_matches_lists_them(monkeypatch, tmp_path):
    """A prefix is ambiguous rather than wrong, so the error has to say which
    runs it matched -- picking one silently would evaluate the wrong policy."""
    api = Mock()
    api.runs.return_value = [
        SimpleNamespace(id="a", name="run-name-a"),
        SimpleNamespace(id="b", name="run-name-b"),
    ]
    monkeypatch.setattr(wandb_utils.wandb, "Api", Mock(return_value=api))
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError, match="too many found") as caught:
        wandb_utils.WandbApiHandler("name:entity/project/run-name")

    assert "run-name-a" in str(caught.value)
    assert "run-name-b" in str(caught.value)
    api.run.assert_not_called()


def test_unknown_run_path_tag_is_refused(monkeypatch, tmp_path):
    api = Mock()
    monkeypatch.setattr(wandb_utils.wandb, "Api", Mock(return_value=api))
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError, match="must start with 'id:' or 'name:'"):
        wandb_utils.WandbApiHandler("nam:entity/project/run-name")

    api.run.assert_not_called()
    api.runs.assert_not_called()


@pytest.mark.parametrize("name", ["../escape", "nested/name"])
def test_a_name_that_is_not_one_path_component_gets_no_cache_link(monkeypatch, tmp_path, name):
    # Both links could be made (the parent of each exists): only the component check
    # keeps them out of the tree.
    api = Mock()
    api.run.return_value = _run(name=name)
    monkeypatch.setattr(wandb_utils.wandb, "Api", Mock(return_value=api))
    workdir = tmp_path / "work"
    workdir.mkdir()
    monkeypatch.chdir(workdir)
    (workdir / "wandb_downloads" / "nested").mkdir(parents=True)

    wandb_utils.WandbApiHandler("id:entity/project/runs/run-id")

    links = [path for path in tmp_path.rglob("*") if path.is_symlink()]
    assert links == []


def test_a_plain_name_links_to_the_run_cache(monkeypatch, tmp_path):
    api = Mock()
    api.run.return_value = _run()
    monkeypatch.setattr(wandb_utils.wandb, "Api", Mock(return_value=api))
    monkeypatch.chdir(tmp_path)

    wandb_utils.WandbApiHandler("id:entity/project/runs/run-id")

    assert os.readlink(tmp_path / "wandb_downloads" / "run-name") == "run-id"


@pytest.mark.parametrize("name", ["", ".", ".."])
def test_a_name_that_is_the_cache_root_or_its_parent_gets_no_cache_link(
    monkeypatch, tmp_path, name
):
    # One path component each, but naming wandb_downloads/ or the directory above it, which
    # os.symlink refuses to replace.
    api = Mock()
    api.run.return_value = _run(name=name)
    monkeypatch.setattr(wandb_utils.wandb, "Api", Mock(return_value=api))
    monkeypatch.chdir(tmp_path)

    wandb_utils.WandbApiHandler("id:entity/project/runs/run-id")

    assert [path for path in tmp_path.rglob("*") if path.is_symlink()] == []
    assert (tmp_path / "wandb_downloads" / "run-id" / ".run_name").read_text() == name


def test_a_name_holding_a_nul_gets_no_cache_link(monkeypatch, tmp_path):
    api = Mock()
    api.run.return_value = _run(name="run\x00name")
    monkeypatch.setattr(wandb_utils.wandb, "Api", Mock(return_value=api))
    monkeypatch.chdir(tmp_path)

    handler = wandb_utils.WandbApiHandler("id:entity/project/runs/run-id")

    assert handler.save_dir == "wandb_downloads/run-id"
    assert [path for path in tmp_path.rglob("*") if path.is_symlink()] == []


def test_a_run_whose_cache_is_another_runs_name_link_is_refused(monkeypatch, tmp_path):
    """A run named after another run's id plants wandb_downloads/<that id> as a link to its own
    cache; resolving the other run must not read or write through it."""
    api = Mock()
    api.run.side_effect = [_run(run_id="first", name="second"), _run(run_id="second")]
    monkeypatch.setattr(wandb_utils.wandb, "Api", Mock(return_value=api))
    monkeypatch.chdir(tmp_path)
    wandb_utils.WandbApiHandler("id:entity/project/runs/first")
    assert os.readlink(tmp_path / "wandb_downloads" / "second") == "first"

    with pytest.raises(ValueError, match="wandb_downloads/second is another run's name link"):
        wandb_utils.WandbApiHandler("id:entity/project/runs/second")

    assert (tmp_path / "wandb_downloads" / "first" / ".run_name").read_text() == "second"
