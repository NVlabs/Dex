"""Resolved configuration snapshots for dex-rl training runs."""

from __future__ import annotations

import os
from collections.abc import Mapping
from enum import Enum
from typing import Any

import numpy as np
import torch
import yaml

CONFIG_SECTION_FILES = {"agent": "agent_cfg.yaml", "env": "env_cfg.yaml"}


def _serializable_config_value(value: Any, path: str) -> Any:
    """Convert an Isaac Lab config value to stable YAML/W&B primitives."""
    if value is None:
        return value
    if isinstance(value, Enum):
        return _serializable_config_value(value.value, path)
    if isinstance(value, np.generic):
        return _serializable_config_value(value.item(), path)
    if isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, slice):
        return f"slice({value.start},{value.stop},{value.step})"
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, torch.Tensor):
        return _serializable_config_value(value.detach().cpu().tolist(), path)
    if isinstance(value, (torch.device, torch.dtype, np.dtype)):
        return str(value)
    if isinstance(value, np.ndarray):
        return _serializable_config_value(value.tolist(), path)
    if isinstance(value, Mapping):
        converted = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"config key at {path} must be a string, got {key!r}")
            converted[key] = _serializable_config_value(item, f"{path}.{key}")
        return converted
    if isinstance(value, (list, tuple)):
        return [
            _serializable_config_value(item, f"{path}[{index}]") for index, item in enumerate(value)
        ]
    if isinstance(value, (set, frozenset)):
        return [
            _serializable_config_value(item, f"{path}[{index}]")
            for index, item in enumerate(sorted(value, key=repr))
        ]
    raise TypeError(
        f"config value at {path} is not serializable: "
        f"{type(value).__module__}.{type(value).__qualname__}"
    )


def _make_config_serializable(config: dict[str, Any]) -> dict[str, Any]:
    """Normalize a config to the primitive representation shared by YAML and W&B."""
    return _serializable_config_value(config, "config")


def build_wandb_config_sections(
    agent_cfg: dict[str, Any], env_cfg: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """Separate resolved agent and environment configuration for W&B.

    The agent's ``env`` section contains source overrides that have already
    been applied to ``env_cfg``. Keeping it in both namespaces makes the W&B
    schema ambiguous, while the saved dex-rl experiment YAML still preserves
    those source overrides for reconstruction.

    Args:
        agent_cfg: Fully resolved dex-rl experiment configuration.
        env_cfg: Fully resolved and finalized Isaac Lab environment config.

    Returns:
        Nested ``agent`` and ``env`` W&B configuration sections.
    """
    wandb_agent_cfg = dict(agent_cfg)
    wandb_agent_cfg.pop("env", None)
    return {
        "agent": _make_config_serializable(wandb_agent_cfg),
        "env": _make_config_serializable(env_cfg),
    }


def save_config_sections(run_dir: str, sections: dict[str, dict[str, Any]]) -> list[str]:
    """Save the exact resolved agent and env snapshots used for W&B.

    Args:
        run_dir: Root directory for the training run.
        sections: Nested ``agent`` and ``env`` W&B config sections.

    Returns:
        Paths to the saved YAML files.

    Raises:
        ValueError: If the expected config sections are not present exactly.
    """
    if sections.keys() != CONFIG_SECTION_FILES.keys():
        raise ValueError(
            "resolved config sections must be exactly "
            f"{sorted(CONFIG_SECTION_FILES)}, got {sorted(sections)}"
        )

    config_dir = os.path.join(run_dir, "configs")
    os.makedirs(config_dir, exist_ok=True)
    paths = []
    for section, filename in CONFIG_SECTION_FILES.items():
        path = os.path.join(config_dir, filename)
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(sections[section], f, sort_keys=False)
        paths.append(path)
    return paths
