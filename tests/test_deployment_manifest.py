import os
from pathlib import Path

import pytest
import yaml

from dextrah.deployment.manifest import (
    DEPLOYMENT_MANIFEST_VERSION,
    DeploymentManifest,
)


def _manifest() -> DeploymentManifest:
    return DeploymentManifest(
        version=DEPLOYMENT_MANIFEST_VERSION,
        framework="dex_rl",
        policy_config="configs/dex_rl_exp.yaml",
        physics_dt=1.0 / 120.0,
        env_decimation=2,
    )


def test_manifest_roundtrip_and_policy_config_resolution(tmp_path: Path) -> None:
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    policy_config = config_dir / "dex_rl_exp.yaml"
    policy_config.write_text("algorithm: ppo\n", encoding="utf-8")
    path = tmp_path / "deployment_manifest.yaml"

    _manifest().save(str(path))
    restored = DeploymentManifest.load(str(path))

    assert restored == _manifest()
    assert restored.resolve_policy_config(str(tmp_path)) == str(policy_config)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("version", 2),
        ("framework", "unknown"),
        ("policy_config", os.path.join("..", "config.yaml")),
        ("physics_dt", 0.0),
        ("env_decimation", 0),
        ("env_decimation", True),
    ],
)
def test_manifest_rejects_invalid_fields(field: str, value: str | int | float | bool) -> None:
    data = {
        "version": DEPLOYMENT_MANIFEST_VERSION,
        "framework": "dex_rl",
        "policy_config": "configs/dex_rl_exp.yaml",
        "physics_dt": 1.0 / 120.0,
        "env_decimation": 2,
    }
    data[field] = value

    with pytest.raises(ValueError):
        DeploymentManifest(**data)


def test_manifest_rejects_unknown_fields(tmp_path: Path) -> None:
    path = tmp_path / "deployment_manifest.yaml"
    data = {
        "version": DEPLOYMENT_MANIFEST_VERSION,
        "framework": "dex_rl",
        "policy_config": "configs/dex_rl_exp.yaml",
        "physics_dt": 1.0 / 120.0,
        "env_decimation": 2,
        "unexpected": 1,
    }
    path.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(ValueError, match="unknown fields"):
        DeploymentManifest.load(str(path))
