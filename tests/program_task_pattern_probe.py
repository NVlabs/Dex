"""Fresh-process probes for task registration before simulator startup."""

from __future__ import annotations

import functools
import importlib
import importlib.abc
import importlib.machinery
import os
import runpy
import sys
from pathlib import Path
from types import ModuleType

from huggingface_hub.constants import HF_HUB_CACHE

ROOT = Path(__file__).resolve().parents[1]
# Resolve once from the inherited environment or the default cache location.
ASSET_CACHE_ROOT = Path(HF_HUB_CACHE).resolve()


class SimulatorBlocker(importlib.abc.MetaPathFinder):
    """Make simulator imports unavailable while retaining ordinary Python packages."""

    def __init__(self, roots: set[str]) -> None:
        self.roots = roots

    def find_spec(
        self, fullname: str, path: list[str] | None = None, target: ModuleType | None = None
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname.split(".")[0] in self.roots:
            raise ModuleNotFoundError(f"Simulator import blocked: {fullname}", name=fullname)
        return None


SCAFFOLD_TASK = "Dextrah-KukaAllegro-Pose-Lift-Program"


def refuse_mounted_assets(
    event: str, args: tuple[object, ...], readable: tuple[Path, ...] = ()
) -> None:
    """Reject attempted reads of the configured published-tree cache, except under the
    ``readable`` tree payloads."""
    if event == "open" and isinstance(args[0], (str, bytes)):
        path = str(args[0])
        # Resolve only the directory: a tree's files link to cache blobs outside its snapshot.
        opened = Path(os.path.abspath(path))
        located = opened.parent.resolve() / opened.name
        cached = located.is_relative_to(ASSET_CACHE_ROOT) and not any(
            located.is_relative_to(root) for root in readable
        )
        if cached:
            raise AssertionError(f"Mounted asset access before scene construction: {path}")


def bind_robot_trees(task_id: str) -> tuple[Path, ...]:
    """Bind the trees fabrics-sim pins for ``task_id``, its robot model among them, as a fresh run
    does, and return their payload directories: the only cache the scaffold reads."""
    from dextrah.assets.trees import bind_trees, fabrics_tree_pins, task_trees, tree_root
    from dextrah.envs import register_task

    register_task(task_id)
    pins = fabrics_tree_pins(task_trees(task_id))
    bind_trees(pins, pinned_by="fabrics-sim robot_trees.yaml")
    return tuple(tree_root(tree).resolve() for tree in pins)


def registration() -> None:
    import gymnasium as gym

    import dextrah.envs as envs
    from dextrah.assets.trees import TASK_TREES_KWARG
    from dextrah.envs.registration import PROGRAM_ENV_ENTRY_POINT, SUPPLIED_BY_RUN, AgentYaml

    all_ids: set[str] = set()
    for name in envs.PROGRAM_TASK_MODULES:
        before = set(gym.registry)
        module = importlib.import_module(name)
        assert isinstance(module.TASKS, tuple), name
        declared = {entry.id for entry in module.TASKS}
        assert len(declared) == len(module.TASKS), name
        assert not all_ids & declared, name
        assert set(gym.registry) - before == declared, name
        all_ids.update(declared)
        for entry in module.TASKS:
            spec = gym.spec(entry.id)
            assert spec.entry_point == PROGRAM_ENV_ENTRY_POINT, entry.id
            expected = {"env_cfg_entry_point": entry.cfg_cls}
            if isinstance(entry.agent, AgentYaml):
                expected[entry.agent.key.value] = entry.agent.entry
            else:
                assert entry.agent is SUPPLIED_BY_RUN, entry.id
            if entry.asset_trees:
                expected[TASK_TREES_KWARG] = dict(entry.asset_trees)
            assert spec.kwargs == expected, entry.id
    assert envs.list_tasks() == sorted(all_ids)
    for task_id in all_ids:
        envs.register_task(task_id)
    assert not any("graph_env" in name for name in sys.modules)


def specs() -> None:
    package = "dextrah.program.specs"
    for path in sorted((ROOT / "src" / Path(*package.split("."))).rglob("*.py")):
        relative = path.relative_to(ROOT / "src").with_suffix("")
        importlib.import_module(".".join(relative.parts).removesuffix(".__init__"))
    assert not any(
        name == "dextrah.robots" or name.startswith("dextrah.robots.") for name in sys.modules
    )


def main(mode: str) -> None:
    roots = {"isaacsim", "omni", "carb"}
    if mode != "play":
        roots.add("isaaclab")
    if mode in ("registration", "specs", "play"):
        roots.add("pxr")
    sys.meta_path.insert(0, SimulatorBlocker(roots))
    readable = bind_robot_trees(SCAFFOLD_TASK) if mode == "scaffold" else ()
    sys.addaudithook(functools.partial(refuse_mounted_assets, readable=readable))
    if mode == "registration":
        registration()
    elif mode == "specs":
        specs()
    elif mode == "play":
        # The launcher argument parser is plain Python; Kit and USD stay unavailable.
        sys.argv = [str(ROOT / "scripts/rl/play.py"), "--help"]
        try:
            runpy.run_path(sys.argv[0], run_name="__main__")
        except SystemExit as exc:
            assert exc.code == 0, exc.code
        else:
            raise AssertionError("play --help did not exit")
    elif mode == "scaffold":
        from dextrah.deployment.program.scaffold import program_scaffold

        env = program_scaffold(SCAFFOLD_TASK, "cpu", ())
        assert env.num_envs == 1
        assert env.profile.cfg.name == env.cfg.profile_cfg.name
    else:
        raise ValueError(f"Unknown probe: {mode}")
    print(f"TASK-PATTERN-OK {mode}")


if __name__ == "__main__":
    main(sys.argv[1])
