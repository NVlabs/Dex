"""Robot CLI entry points refuse missing pins before opening their transports."""

import importlib
import sys
from pathlib import Path

import pytest
import torch

from dextrah.assets.trees import AssetPinError
from dextrah.deployment.checkpoint_metadata import CheckpointMetadata, sidecar_path
from dextrah.program.obs_layout import ObsLayout, ObsPart, RoleObs, observation_catalog

from .conftest import BC_TASK


@pytest.mark.parametrize(
    ("module_name", "arguments"),
    [
        (
            "dextrah.deployment.program.launch",
            [
                "--task",
                BC_TASK,
                "--plan",
                "absent",
                "--env_hydra_args",
                "absent",
                "--manifest",
                "absent",
                "--shm_name",
                "unused",
                "--device",
                "cpu",
                "--bind_address",
                "127.0.0.1",
                "--mock",
            ],
        ),
        (
            "dextrah.deployment.play_viser",
            [
                "--robot_host",
                "10.0.0.2",
                "--plan",
                "absent",
                "--cell",
                "absent",
                "--task",
                BC_TASK,
                "--env_hydra_args",
                "absent",
            ],
        ),
    ],
)
def test_robot_cli_refuses_before_profile_or_transports(
    module_name: str,
    arguments: list[str],
    registered_task: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = tmp_path / "policy.pth"
    config = tmp_path / "dex_rl_exp.yaml"
    torch.save({"model": {}}, checkpoint)
    config.write_text(f"task: {registered_task}\n")
    if module_name == "dextrah.deployment.program.launch":
        record = RoleObs(policy=ObsLayout("fixture", (ObsPart("x", 1),))).contract(
            {"policy": {"x": torch.zeros(1, 1)}}, action_dim=1, basis={}
        )
        sidecar = sidecar_path(str(checkpoint))
        CheckpointMetadata(obs_contract=observation_catalog(record)).save(sidecar)
        arguments = [*arguments, "--sidecar", sidecar]
    monkeypatch.setattr(
        sys,
        "argv",
        [module_name, *arguments, "--checkpoint", str(checkpoint), "--policy_config", str(config)],
    )
    module = importlib.import_module(module_name)
    with pytest.raises(AssetPinError, match="robot, scene"):
        module.main()
