"""The program task index: each id is declared once, by one module, and only listed ids register."""

import importlib
import re
import sys
import types

import gymnasium as gym
import pytest

import dextrah.envs as envs
from dextrah.assets.trees import TreeUse, task_trees
from dextrah.envs.registration import (
    PROGRAM_ENV_ENTRY_POINT,
    SUPPLIED_BY_RUN,
    AgentKey,
    AgentYaml,
    TaskEntry,
    register_program_tasks,
)
from tests.program.test_program_env_cfg import MinimalProgramCfg


def test_an_id_declared_twice_in_one_module_is_refused() -> None:
    entry = TaskEntry("Dextrah-Duplicate-Program", MinimalProgramCfg, SUPPLIED_BY_RUN)
    with pytest.raises(ValueError, match="declared twice.*Dextrah-Duplicate-Program"):
        register_program_tasks((entry, entry))


@pytest.mark.parametrize("agent", [None, "dextrah.envs.agents:dex_rl_ppo_cfg.yaml"])
def test_a_malformed_agent_is_refused_before_any_task_registers(
    monkeypatch: pytest.MonkeyPatch, agent: object
) -> None:
    monkeypatch.setattr(gym.envs.registration, "registry", {})
    valid = TaskEntry("Dextrah-Valid-Program", MinimalProgramCfg, SUPPLIED_BY_RUN)
    malformed = TaskEntry("Dextrah-Malformed-Program", MinimalProgramCfg, agent)
    with pytest.raises(TypeError, match=f"Dextrah-Malformed-Program.*got {re.escape(repr(agent))}"):
        register_program_tasks((valid, malformed))
    assert gym.envs.registration.registry == {}


def test_an_agent_yaml_registers_its_key_and_supplied_by_run_registers_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gym.envs.registration, "registry", {})
    agent = AgentYaml(AgentKey.DAGGER, "dextrah.envs.agents", "dex_rl_dagger_cfg.yaml")
    register_program_tasks(
        (
            TaskEntry("Dextrah-Yaml-Program", MinimalProgramCfg, agent),
            TaskEntry("Dextrah-Run-Program", MinimalProgramCfg, SUPPLIED_BY_RUN),
        )
    )
    registry = gym.envs.registration.registry
    assert registry["Dextrah-Yaml-Program"].entry_point == PROGRAM_ENV_ENTRY_POINT
    assert registry["Dextrah-Yaml-Program"].kwargs == {
        "env_cfg_entry_point": MinimalProgramCfg,
        "dex_rl_dagger_entry_point_cfg": "dextrah.envs.agents:dex_rl_dagger_cfg.yaml",
    }
    assert registry["Dextrah-Run-Program"].kwargs == {"env_cfg_entry_point": MinimalProgramCfg}


def test_an_id_declared_by_two_modules_is_refused_naming_both(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner = envs.PROGRAM_TASK_MODULES[0]
    task_id = importlib.import_module(owner).TASKS[0].id
    module = types.ModuleType("duplicate_task_gym_setup")
    module.TASKS = (TaskEntry(task_id, MinimalProgramCfg, SUPPLIED_BY_RUN),)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(envs, "PROGRAM_TASK_MODULES", (*envs.PROGRAM_TASK_MODULES, module.__name__))
    with pytest.raises(
        ValueError, match=f"{task_id} is declared by both {owner} and {module.__name__}"
    ):
        envs.list_tasks()


def test_an_unknown_id_is_refused() -> None:
    with pytest.raises(ValueError, match="Unknown task: Dextrah-Unknown-Program"):
        envs.register_task("Dextrah-Unknown-Program")


def test_a_task_entrys_asset_trees_are_what_task_trees_reads() -> None:
    trees = {"robot": TreeUse(robot=True), "scene": TreeUse(robot=False)}
    entries = (
        TaskEntry("Dextrah-Trees-Program", MinimalProgramCfg, SUPPLIED_BY_RUN, asset_trees=trees),
        TaskEntry("Dextrah-NoTrees-Program", MinimalProgramCfg, SUPPLIED_BY_RUN),
    )
    register_program_tasks(entries)
    try:
        assert task_trees("Dextrah-Trees-Program") == trees
        assert task_trees("Dextrah-NoTrees-Program") == {}
    finally:
        for entry in entries:
            del gym.registry[entry.id]


def test_a_task_entry_declaring_trees_stays_hashable_and_compares_its_trees() -> None:
    trees = {"robot": TreeUse(robot=True)}
    entry = TaskEntry(
        "Dextrah-Trees-Program", MinimalProgramCfg, SUPPLIED_BY_RUN, asset_trees=trees
    )
    bare = TaskEntry("Dextrah-Trees-Program", MinimalProgramCfg, SUPPLIED_BY_RUN)
    assert len({entry, bare}) == 2
