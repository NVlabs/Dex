"""A camera smoke requires successful checks as well as a clean child exit."""

import subprocess
import sys

import pytest
import torch

from scripts.program import camera_rig_smoke


@pytest.mark.parametrize("returncode", [0, 1])
@pytest.mark.parametrize("completed", [False, True])
def test_child_must_complete_checks_and_exit_cleanly(
    returncode: int,
    completed: bool,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    task_id = "Dextrah-RizonSharpa-Lift-Distill-Program"
    output = "sensor diagnostics\n"
    if completed:
        output += f"CAMERA_RIG_OK {task_id}: checked\n"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "camera_rig_smoke.py",
            "--rigs",
            task_id,
            "--envs",
            "16",
            "--steps",
            "20",
            "--device",
            "cuda:2",
        ],
    )

    def child(
        command: list[str],
        *,
        env: dict[str, str],
        stdout: int,
        stderr: int,
        text: bool,
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        assert command[2:] == [
            "--child",
            "--rigs",
            task_id,
            "--envs",
            "16",
            "--steps",
            "20",
            "--device",
            "cuda:2",
        ]
        return subprocess.CompletedProcess(command, returncode, stdout=output)

    monkeypatch.setattr(camera_rig_smoke.subprocess, "run", child)
    if returncode == 0 and completed:
        camera_rig_smoke.main()
        assert capsys.readouterr().out == output
    else:
        with pytest.raises(SystemExit, match=f"camera rig smoke failed:.*{task_id}"):
            camera_rig_smoke.main()
        assert f"FAILED {task_id} (exit {returncode})" in capsys.readouterr().out


@pytest.mark.parametrize("bad", ["nan", "nonunit", "shape"])
def test_camera_pose_rejects_invalid_geometry(bad: str) -> None:
    pose = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])
    if bad == "nan":
        pose[0, 0] = float("nan")
    elif bad == "nonunit":
        pose[0, 6] = 2.0
    elif bad == "shape":
        pose = pose[:, :6]
    with pytest.raises(AssertionError):
        camera_rig_smoke.check_pose("left", pose, 1)


def test_camera_pose_accepts_a_unit_quaternion() -> None:
    camera_rig_smoke.check_pose("left", torch.tensor([[1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0]]), 1)


def test_camera_smoke_requires_rgb_streams() -> None:
    from dextrah.envs.kuka_allegro.lift.program_env_cfg import (
        DextrahKukaAllegroLiftDistillDepthProgramEnvCfg,
        DextrahKukaAllegroLiftDistillProgramEnvCfg,
    )

    with pytest.raises(ValueError, match="depth task.*left.*RGB"):
        camera_rig_smoke.validate_rgb_rig(
            "depth task", DextrahKukaAllegroLiftDistillDepthProgramEnvCfg().cameras
        )
    with pytest.raises(ValueError, match="state task.*at least one"):
        camera_rig_smoke.validate_rgb_rig("state task", {})
    camera_rig_smoke.validate_rgb_rig(
        "stereo task", DextrahKukaAllegroLiftDistillProgramEnvCfg().cameras
    )
