"""Versioned metadata that connects training artifacts to deployment."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, fields

import yaml

DEPLOYMENT_MANIFEST_FILE = "deployment_manifest.yaml"
DEPLOYMENT_MANIFEST_VERSION = 1


@dataclass(frozen=True)
class DeploymentManifest:
    """Deployment facts not owned by the policy config or deployment plan."""

    version: int
    framework: str
    policy_config: str
    physics_dt: float
    env_decimation: int

    def __post_init__(self) -> None:
        if isinstance(self.version, bool) or self.version != DEPLOYMENT_MANIFEST_VERSION:
            raise ValueError(
                f"Unsupported deployment manifest version {self.version}; "
                f"expected {DEPLOYMENT_MANIFEST_VERSION}."
            )
        # Every written manifest carries this field and load() refuses unknown keys, so it
        # stays: dropping it would mean a version bump that strands every trained run.
        if self.framework != "dex_rl":
            raise ValueError(f"Deployment framework must be 'dex_rl', got {self.framework!r}.")
        if not isinstance(self.policy_config, str) or not self.policy_config:
            raise ValueError(
                "Deployment policy_config must be a non-empty run-relative path, "
                f"got {self.policy_config!r}."
            )
        normalized_policy_config = os.path.normpath(self.policy_config)
        if (
            os.path.isabs(self.policy_config)
            or normalized_policy_config == ".."
            or normalized_policy_config.startswith(f"..{os.sep}")
        ):
            raise ValueError(
                f"Deployment policy_config must be a run-relative path, got {self.policy_config!r}."
            )
        if (
            isinstance(self.physics_dt, bool)
            or not isinstance(self.physics_dt, (int, float))
            or self.physics_dt <= 0
        ):
            raise ValueError(f"Deployment physics_dt must be positive, got {self.physics_dt}.")
        if (
            isinstance(self.env_decimation, bool)
            or not isinstance(self.env_decimation, int)
            or self.env_decimation < 1
        ):
            raise ValueError(
                "Deployment env_decimation must be a positive integer, got "
                f"{self.env_decimation!r}."
            )

    def to_bytes(self) -> bytes:
        """Serialize the manifest as UTF-8 safe YAML."""
        return yaml.safe_dump(asdict(self), sort_keys=False).encode("utf-8")

    def save(self, path: str) -> None:
        """Serialize the manifest as safe YAML."""
        with open(path, "wb") as file:
            file.write(self.to_bytes())

    @classmethod
    def load(cls, path: str) -> DeploymentManifest:
        """Load and validate a deployment manifest."""
        with open(path, encoding="utf-8") as file:
            data = yaml.safe_load(file)
        if not isinstance(data, dict):
            raise ValueError(f"Deployment manifest {path} must contain a top-level mapping.")
        required = {field.name for field in fields(cls)}
        missing = sorted(required - set(data))
        extra = sorted(set(data) - required)
        if missing or extra:
            raise ValueError(
                f"Deployment manifest {path} has missing fields {missing} "
                f"and unknown fields {extra}."
            )
        return cls(**data)

    def resolve_policy_config(self, run_dir: str) -> str:
        """Resolve and require the referenced policy configuration."""
        path = os.path.join(run_dir, self.policy_config)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Deployment manifest references missing policy config {path}.")
        return path
