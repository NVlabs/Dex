"""The plug/socket spec names its declared tree's USD, which each entry point binds before the
scene resolves it."""

from pathlib import Path

import pytest

from dextrah.assets.tree_paths import local_path
from dextrah.assets.trees import AssetPinError, TreeUse, bind_trees, task_trees, tree_root
from dextrah.envs.registration import TaskEntry
from dextrah.envs.rizon_sharpa.insertion.plug_socket.gym_setup import TASKS
from dextrah.envs.rizon_sharpa.insertion.plug_socket.spec import (
    PLUG_SOCKET_USD,
    rizon_sharpa_plug_socket_insertion,
)

from .conftest import PLAIN_TASK, Publish


def _assert_resolves_to_the_bound_usd(usd_path: str) -> None:
    """The spec's reference resolves to the bound tree's USD."""
    bound = tree_root("plug_socket_insertion_rl") / "plug_socket.usd"
    assert usd_path == PLUG_SOCKET_USD
    assert Path(local_path(usd_path)).resolve() == bound.resolve()
    assert bound.is_file()


def _probe_recipe(published: Publish, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the probe's configured recipes at real cached fixture trees."""
    from dextrah.training.launch import load_recipe
    from tests.program.asset_bindings import PROBE_ASSET_RECIPES

    source = PROBE_ASSET_RECIPES[TASKS[0].id]
    original_roots = load_recipe(str(source)).assets_of(None)
    pins = {
        "plug_socket_insertion_rl": published(
            "hf://datasets/test/assets/datasets/plug_socket_insertion_rl",
            {"plug_socket.usd": b"#usda 1.0\n"},
        ),
        "scene_objects": published("hf://datasets/test/assets/objects/scene_objects"),
    }
    assert set(original_roots) == set(pins)
    robot_pins = {
        tree: published(f"hf://datasets/test/assets/robots/{tree}")
        for tree in ("rizon4s_sharpa", "fabrics_objects")
    }
    monkeypatch.setattr("dextrah.assets.trees.robot_tree_pins", lambda: robot_pins)
    text = source.read_text()
    for tree, pin in pins.items():
        text = text.replace(original_roots[tree], pin)
    recipe = tmp_path / source.name
    recipe.write_text(text)
    for task in TASKS:
        if task.id in PROBE_ASSET_RECIPES:
            monkeypatch.setitem(PROBE_ASSET_RECIPES, task.id, recipe)
    bind_trees({}, pinned_by="fresh simulator process")
    return recipe


@pytest.mark.parametrize("task", TASKS, ids=lambda entry: entry.id)
def test_plug_socket_spec_names_the_bound_tree_usd(
    task: TaskEntry,
    published: Publish,
) -> None:
    pin = published(
        "hf://datasets/test/assets/datasets/plug_socket_insertion_rl",
        {"plug_socket.usd": b"#usda 1.0\n"},
    )
    bind_trees({"plug_socket_insertion_rl": pin}, pinned_by="plug/socket recipe")
    assert task_trees(task.id) == {
        "rizon4s_sharpa": TreeUse(robot=True),
        "fabrics_objects": TreeUse(robot=True),
        "plug_socket_insertion_rl": TreeUse(robot=False),
        "scene_objects": TreeUse(robot=False),
    }
    spec = task.cfg_cls().program_inputs()["spec"]
    _assert_resolves_to_the_bound_usd(spec.object.usd_path)
    assert spec.fixture.usd_path == spec.object.usd_path
    assert spec.object.usd_subprim_path == "/World/Male"
    assert spec.fixture.usd_subprim_path == "/World/Female"


@pytest.mark.parametrize("boundary", ["parent", "child"])
def test_plug_socket_physx_binds_before_build(
    published: Publish,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    boundary: str,
) -> None:
    from subprocess import CompletedProcess
    from types import SimpleNamespace

    from tests.program import test_rs_insertion_specs as probe

    _probe_recipe(published, tmp_path, monkeypatch)
    monkeypatch.setattr(probe.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        probe.subprocess,
        "run",
        lambda *args, **kwargs: CompletedProcess([], 0, probe.fmb.GPU_PROBE_OK),
    )

    if boundary == "parent":
        probe.test_registered_task_on_the_simulator(probe.PLUG_SOCKET)
    elif boundary == "child":

        def fail_exit(code: int) -> None:
            raise RuntimeError(f"PhysX child exited: {code}")

        monkeypatch.setattr(probe.os, "_exit", fail_exit)
        monkeypatch.setattr(probe.fmb, "REGISTERED", {})
        monkeypatch.setattr(probe.fmb, "run_gpu_probe", lambda app, task_id: None)
        probe.run_gpu_probe(SimpleNamespace(), probe.PLUG_SOCKET)
        cell, layout = probe.fmb.REGISTERED[probe.PLUG_SOCKET]
        _assert_resolves_to_the_bound_usd(cell.spec.fixture.usd_path)
        assert layout == probe.TEACHER
    else:
        raise ValueError(boundary)


@pytest.mark.parametrize("boundary", ["parent", "child"])
def test_plug_socket_chain_binds_before_build(
    published: Publish,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    boundary: str,
) -> None:
    import sys
    from subprocess import CompletedProcess
    from types import SimpleNamespace

    from dex_rl.utils import env as host_env

    from tests.program import test_insertion_chains as probe

    recipe = _probe_recipe(published, tmp_path, monkeypatch)
    monkeypatch.setattr("tests.recipe_paths.RECIPE_DIR", tmp_path)
    monkeypatch.setattr(probe.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        probe.subprocess,
        "run",
        lambda *args, **kwargs: CompletedProcess([], 0, probe.GPU_PROBE_OK),
    )
    if boundary == "parent":
        probe.test_recipe_first_stage_on_the_simulator(recipe.stem)
    elif boundary == "child":

        class SpecReady(Exception):
            pass

        def stop_before_simulation(task_id: str, device: str, num_envs: int) -> None:
            _assert_resolves_to_the_bound_usd(rizon_sharpa_plug_socket_insertion().object.usd_path)
            raise SpecReady

        def propagate_probe_error(code: int) -> None:
            error = sys.exception()
            assert error is not None
            raise error

        monkeypatch.setattr(host_env, "parse_isaac_env_cfg", stop_before_simulation)
        monkeypatch.setattr(probe.os, "_exit", propagate_probe_error)
        with pytest.raises(SpecReady):
            probe.run_gpu_probe(SimpleNamespace(), recipe.stem)
    else:
        raise ValueError(boundary)


def test_plug_socket_spec_builds_unbound_and_resolves_only_bound() -> None:
    bind_trees({}, pinned_by="unbound test")
    spec = rizon_sharpa_plug_socket_insertion()
    with pytest.raises(AssetPinError, match="plug_socket_insertion_rl.*not bound"):
        local_path(spec.object.usd_path)


def test_simulator_probe_without_trees_clears_existing_binding(published: Publish) -> None:
    from tests.program.asset_bindings import bind_probe_assets

    pin = published(
        "hf://datasets/test/assets/datasets/plug_socket_insertion_rl",
        {"plug_socket.usd": b"#usda 1.0\n"},
    )
    bind_trees({"plug_socket_insertion_rl": pin}, pinned_by="existing task")
    bind_probe_assets(PLAIN_TASK)
    with pytest.raises(AssetPinError, match="plug_socket_insertion_rl.*not bound"):
        tree_root("plug_socket_insertion_rl")


@pytest.mark.parametrize("task", TASKS, ids=lambda entry: entry.id)
@pytest.mark.parametrize("declared", [False, True])
def test_simulator_probe_checks_stage_agent_trees(
    published: Publish,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    task: TaskEntry,
    declared: bool,
) -> None:
    import yaml

    from dextrah.training.launch import load_recipe
    from tests.program.asset_bindings import bind_probe_assets

    recipe = _probe_recipe(published, tmp_path, monkeypatch)
    pin = published("hf://datasets/test/assets/objects/agent_scene")
    agent = tmp_path / "agent.yaml"
    included = tmp_path / "agent_assets.yaml"
    included.write_text("asset_trees: [agent_scene]\n" if declared else "{}\n")
    agent.write_text("_include: agent_assets.yaml\n")
    config = yaml.safe_load(recipe.read_text())
    for stage in load_recipe(str(recipe)).stages:
        if stage.cli_args["task"] == task.id:
            config["stages"][stage.name]["config_path"] = str(agent)
            config["stages"][stage.name]["assets"] = {"agent_scene": pin}
    recipe.write_text(yaml.safe_dump(config))

    if declared:
        bind_probe_assets(task.id)
        assert (tree_root("agent_scene") / "data/readme.txt").read_text() == (
            "hf://datasets/test/assets/objects/agent_scene"
        )
        # The other stage must not inherit this stage's agent-only tree.
        other_task = next(entry for entry in TASKS if entry.id != task.id)
        bind_probe_assets(other_task.id)
        with pytest.raises(AssetPinError, match="agent_scene.*not bound"):
            tree_root("agent_scene")
    else:
        with pytest.raises(AssetPinError, match="agent_scene"):
            bind_probe_assets(task.id)


def test_plug_socket_newton_child_binds_before_build(
    published: Publish,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    from types import SimpleNamespace

    import isaaclab_tasks.utils as task_utils

    from tests.program import test_newton_smoke as probe

    _probe_recipe(published, tmp_path, monkeypatch)

    class SpecReady(Exception):
        pass

    def stop_before_simulation(
        task_id: str, device: str, num_envs: int, overrides: list[str]
    ) -> None:
        _assert_resolves_to_the_bound_usd(rizon_sharpa_plug_socket_insertion().object.usd_path)
        raise SpecReady

    def propagate_probe_error(code: int) -> None:
        error = sys.exception()
        assert error is not None
        raise error

    monkeypatch.setattr(probe, "audit_graph_owned_allocations", lambda: [])
    monkeypatch.setattr(task_utils, "parse_env_cfg", stop_before_simulation)
    monkeypatch.setattr(probe.os, "_exit", propagate_probe_error)
    with pytest.raises(SpecReady):
        probe.run_newton_probe(SimpleNamespace(close=lambda: None), TASKS[0].id, steps=1)


def test_simulator_probe_without_a_recipe_binds_the_suite_pins(
    published: Publish, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.program import asset_bindings

    task_id = TASKS[0].id
    monkeypatch.delitem(asset_bindings.PROBE_ASSET_RECIPES, task_id)
    pins = {
        "plug_socket_insertion_rl": published(
            "hf://datasets/test/assets/datasets/plug_socket_insertion_rl",
            {"plug_socket.usd": b"#usda 1.0\n"},
        ),
        "scene_objects": published("hf://datasets/test/assets/objects/scene_objects"),
        "rizon4s_sharpa": published("hf://datasets/test/assets/robots/rizon4s_sharpa"),
        "fabrics_objects": published("hf://datasets/test/assets/objects/fabrics_objects"),
        "unrelated": published("hf://datasets/test/assets/objects/unrelated"),
    }
    monkeypatch.setattr(asset_bindings, "suite_tree_pins", lambda: pins)
    monkeypatch.setattr(
        "dextrah.assets.trees.robot_tree_pins",
        lambda: {tree: pins[tree] for tree in ("rizon4s_sharpa", "fabrics_objects")},
    )
    asset_bindings.bind_probe_assets(task_id)
    _assert_resolves_to_the_bound_usd(rizon_sharpa_plug_socket_insertion().object.usd_path)
    assert (tree_root("scene_objects") / "data/readme.txt").read_text() == (
        "hf://datasets/test/assets/objects/scene_objects"
    )
    with pytest.raises(AssetPinError, match="unrelated.*not bound"):
        tree_root("unrelated")


@pytest.mark.parametrize("task", TASKS, ids=lambda entry: entry.id)
def test_simulator_probe_binds_its_recipe_tree(
    published: Publish,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    task: TaskEntry,
) -> None:
    from tests.program.asset_bindings import bind_probe_assets

    _probe_recipe(published, tmp_path, monkeypatch)
    bind_probe_assets(task.id)
    _assert_resolves_to_the_bound_usd(rizon_sharpa_plug_socket_insertion().object.usd_path)
