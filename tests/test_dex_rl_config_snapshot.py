import ast
import copy
import os
import sys
from enum import Enum, IntEnum
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from dex_rl.config import TrainingRunConfig

from dextrah.training.dex_rl_config_snapshot import (
    build_wandb_config_sections,
    save_config_sections,
)


def test_wandb_sections_move_applied_env_overrides_to_resolved_env():
    agent_cfg = {
        "algorithm": "ppo",
        "policy": {"type": "test"},
        "env": {"objects_dir": "override"},
    }
    env_cfg = {
        "objects_dir": "override",
        "sim": {"dt": 1.0 / 120.0},
        "reward": {"weight": 4.0},
    }

    sections = build_wandb_config_sections(agent_cfg, env_cfg)

    assert sections == {
        "agent": {"algorithm": "ppo", "policy": {"type": "test"}},
        "env": {
            "objects_dir": "override",
            "sim": {"dt": 1.0 / 120.0},
            "reward": {"weight": 4.0},
        },
    }
    assert agent_cfg["env"] == {"objects_dir": "override"}


def test_resolved_env_records_values_absent_from_agent_config():
    agent_cfg = {"algorithm": "ppo", "policy": {"type": "test"}}
    env_cfg = {"objects_dir": "cli-only-value"}

    sections = build_wandb_config_sections(agent_cfg, env_cfg)

    assert "env" not in sections["agent"]
    assert sections["env"]["objects_dir"] == "cli-only-value"


def test_save_config_sections_round_trip_yaml(tmp_path):
    agent_cfg = {"algorithm": "ppo", "seed": 42, "policy": {"type": "tést"}}
    env_cfg = {
        "viewer": {"eye": (7.5, 7.5, 7.5)},
        "sim": {"dt": 1.0 / 120.0},
        "graph": {
            "nodes": ["reward", "observations"],
            "joint_ids": slice(None),
            "allowed_modes": frozenset({"sensor", "policy"}),
        },
    }

    sections = build_wandb_config_sections(agent_cfg, env_cfg)
    paths = save_config_sections(str(tmp_path), sections)

    assert paths == [
        str(tmp_path / "configs" / "agent_cfg.yaml"),
        str(tmp_path / "configs" / "env_cfg.yaml"),
    ]
    with open(paths[0], encoding="utf-8") as f:
        assert yaml.safe_load(f) == agent_cfg
    with open(paths[1], encoding="utf-8") as f:
        assert yaml.safe_load(f) == {
            "viewer": {"eye": [7.5, 7.5, 7.5]},
            "sim": {"dt": 1.0 / 120.0},
            "graph": {
                "nodes": ["reward", "observations"],
                "joint_ids": "slice(None,None,None)",
                "allowed_modes": ["policy", "sensor"],
            },
        }


@pytest.mark.parametrize("world_size", [1, 4])
def test_train_snapshot_records_live_runtime_after_loading_saved_config(
    tmp_path: Path, world_size: int
) -> None:
    source = TrainingRunConfig(task="snapshot-test", num_envs=8, device="cpu").to_dict()
    source["runtime"] = {
        "world_size": 32,
        "num_envs_per_process": 1024,
        "total_num_envs": 32768,
    }
    source_yaml = tmp_path / "previous_agent.yaml"
    source_yaml.write_text(yaml.safe_dump(source))
    exp = TrainingRunConfig.from_yaml(str(source_yaml))
    original = copy.deepcopy(exp.to_dict())
    assert "runtime" not in original

    # Execute the launcher's real snapshot expression without booting Isaac Sim.
    path = Path(__file__).resolve().parents[1] / "scripts/rl/train.py"
    tree = ast.parse(path.read_text())
    imports = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        and node.module in {"dex_rl.utils.logger", "dextrah.training.dex_rl_config_snapshot"}
    ]
    assignment = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "wandb_config_sections"
            for target in node.targets
        )
    )
    namespace = {
        "exp": exp,
        "dist_ctx": SimpleNamespace(world_size=world_size),
        "finalized_env_cfg": {"scene": {"num_envs": 8}},
    }
    module = ast.Module(body=[*imports, assignment], type_ignores=[])
    exec(compile(module, str(path), "exec"), namespace)
    sections = namespace["wandb_config_sections"]
    paths = save_config_sections(str(tmp_path), sections)
    saved_agent = yaml.safe_load(Path(paths[0]).read_text())

    assert saved_agent == sections["agent"]
    assert saved_agent["runtime"] == {
        "world_size": world_size,
        "num_envs_per_process": 8,
        "total_num_envs": 8 * world_size,
    }
    assert saved_agent["num_envs"] == 8
    assert yaml.safe_load(Path(paths[1]).read_text()) == sections["env"]
    assert exp.to_dict() == original


def test_serializes_enum_and_numpy_scalar_subclasses():
    class IntegerMode(IntEnum):
        TEACHER = 1

    class StringMode(str, Enum):
        TRAIN = "train"

    sections = build_wandb_config_sections(
        {
            "algorithm": "ppo",
            "integer_mode": IntegerMode.TEACHER,
            "string_mode": StringMode.TRAIN,
        },
        {
            "numpy_string": np.str_("café"),
            "numpy_integer": np.int64(7),
            "numpy_bool": np.bool_(True),
        },
    )

    assert sections == {
        "agent": {"algorithm": "ppo", "integer_mode": 1, "string_mode": "train"},
        "env": {"numpy_string": "café", "numpy_integer": 7, "numpy_bool": True},
    }
    yaml.safe_dump(sections)


def test_real_finalized_kuka_config_is_serializable(tmp_path, monkeypatch):
    resolve_task_config = pytest.importorskip("isaaclab_tasks.utils.hydra").resolve_task_config
    from dextrah.envs import finalize_env_cfg, register_task

    register_task("Dextrah-KukaAllegro-Pose-Lift-Program")
    monkeypatch.setattr(sys, "argv", ["test"])
    env_cfg, _ = resolve_task_config("Dextrah-KukaAllegro-Pose-Lift-Program", "")
    finalize_env_cfg(env_cfg)

    sections = build_wandb_config_sections(
        {"algorithm": "ppo", "env": {"objects_dir": "override"}},
        env_cfg.to_dict(),
    )
    paths = save_config_sections(str(tmp_path), sections)
    path = paths[1]

    with open(path, encoding="utf-8") as f:
        saved = yaml.safe_load(f)
    assert saved["PROGRAM"] == env_cfg.PROGRAM
    assert saved["objects"]["dir"] == env_cfg.objects.dir
    assert saved["decimation"] == env_cfg.decimation
    assert os.path.getsize(path) < 10_000_000
