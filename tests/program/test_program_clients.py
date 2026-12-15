"""The program Viser client consumes recorded plans and refuses incomplete inputs."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pytest

from dextrah.deployment.program import launch as program_launch
from dextrah.deployment.program.ports import input_specs
from tests.conftest import stand_in_run_tree_pins, write_pinned_run
from tests.program.test_program_deploy_schema import DEPLOY_CASES, Head, _export

KA_LIFT = "Dextrah-KukaAllegro-Pose-Lift-Distill-Program"


@pytest.fixture(scope="module", params=DEPLOY_CASES, ids=[case.id for case in DEPLOY_CASES])
def head(request: pytest.FixtureRequest) -> Head:
    return _export(request.param)


def test_viser_plan_scene_builds_every_deployable_stereo_plan(head: Head, tmp_path: Path) -> None:
    """The launcher admits Viser for every plan whose cameras are the stereo pair; the
    scene builds each one from its plan the way the robot host builds its program."""
    from dextrah.deployment.play_viser import _load_plan_scene
    from dextrah.deployment.program.sim_worker import plant_ports

    if set(plant_ports(head.plan).cameras) != set(program_launch.VISER_CAMERAS):
        pytest.skip("the launcher refuses viser: for a plan without the stereo pair")
    plan_path = tmp_path / "deployment_plan.json"
    plan_path.write_text(json.dumps(head.plan))
    tokens_path = tmp_path / "env_hydra_args.txt"
    tokens_path.write_text("")
    # The robots index names each cell by its profile, the Droid's among the stereo plans.
    cell_name = head.env.profile.cfg.name
    scene = _load_plan_scene(str(plan_path), cell_name, head.case.id, str(tokens_path))
    assert scene[0].cfg.name == head.env.profile.cfg.name
    assert scene[6] == input_specs(head.plan, "policy")["img_left_raw"].shape[1:3]


def test_viser_refuses_missing_recorded_env_args(tactile_head: Head, tmp_path: Path) -> None:
    from dextrah.deployment.play_viser import _load_plan_scene

    plan_path = tmp_path / "deployment_plan.json"
    plan_path.write_text(json.dumps(tactile_head.plan))
    with pytest.raises(FileNotFoundError, match="env_hydra_args"):
        _load_plan_scene(
            str(plan_path),
            "rizon4s_sharpa",
            tactile_head.case.id,
            str(tmp_path / "env_hydra_args.txt"),
        )


def test_viser_reads_recorded_preproc_and_plan_table_pose(
    tactile_head: Head, tmp_path: Path
) -> None:
    from dextrah.deployment.play_viser import _load_plan_scene

    plan = json.loads(json.dumps(tactile_head.plan))
    table = plan["processes"]["fabric"]["frozen_nominals"]["table_transforms"][0]
    table[0] += 0.125
    plan_path = tmp_path / "deployment_plan.json"
    plan_path.write_text(json.dumps(plan))
    tokens_path = tmp_path / "env_hydra_args.txt"
    tokens_path.write_text("env.cameras.left.flip=rotate180\n")
    scene = _load_plan_scene(
        str(plan_path), "rizon4s_sharpa", tactile_head.case.id, str(tokens_path)
    )
    assert scene[5] == "left"
    table_x = float(scene[2]["table_0"]["transform"].split()[0])
    assert table_x == pytest.approx(table[0] - scene[0].cfg.robot_base_pos[0])


def test_viser_refuses_a_recorded_camera_the_cell_disagrees_with(
    tactile_head: Head, tmp_path: Path
) -> None:
    from dextrah.deployment.play_viser import _load_plan_scene

    plan = json.loads(json.dumps(tactile_head.plan))
    plan["camera_records"]["img_left_raw"]["cell_camera"] = "right"
    plan_path = tmp_path / "deployment_plan.json"
    plan_path.write_text(json.dumps(plan))
    tokens_path = tmp_path / "env_hydra_args.txt"
    tokens_path.write_text("")
    with pytest.raises(
        ValueError, match="(?s)'rizon4s_sharpa' does not match recorded cameras.*img_left_raw"
    ):
        _load_plan_scene(str(plan_path), "rizon4s_sharpa", tactile_head.case.id, str(tokens_path))


def test_viser_refuses_a_task_other_than_the_plans(tactile_head: Head, tmp_path: Path) -> None:
    from dextrah.deployment.play_viser import _load_plan_scene

    plan_path = tmp_path / "deployment_plan.json"
    plan_path.write_text(json.dumps(tactile_head.plan))
    tokens_path = tmp_path / "env_hydra_args.txt"
    tokens_path.write_text("")
    with pytest.raises(ValueError, match="plan digest .* is not the running declaration"):
        _load_plan_scene(str(plan_path), "rizon4s_sharpa", KA_LIFT, str(tokens_path))


def test_viser_refuses_missing_table_nominal(tactile_head: Head, tmp_path: Path) -> None:
    from dextrah.deployment.play_viser import _load_plan_scene

    plan = json.loads(json.dumps(tactile_head.plan))
    del plan["processes"]["fabric"]["frozen_nominals"]["table_transforms"]
    plan_path = tmp_path / "deployment_plan.json"
    plan_path.write_text(json.dumps(plan))
    tokens_path = tmp_path / "env_hydra_args.txt"
    tokens_path.write_text("")
    with pytest.raises(ValueError, match="STALE PLAN.*table_transforms"):
        _load_plan_scene(str(plan_path), "rizon4s_sharpa", tactile_head.case.id, str(tokens_path))


@pytest.mark.parametrize(
    ("module", "missing", "arguments"),
    [("play_viser", "--robot_host", ["--task", KA_LIFT, "--env_hydra_args", "env_hydra_args.txt"])],
)
def test_client_requires_explicit_host(
    module: str,
    missing: str,
    arguments: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    client = importlib.import_module(f"dextrah.deployment.{module}")
    monkeypatch.setattr(
        sys, "argv", [module, "--plan", "plan.json", "--cell", "kuka_allegro", *arguments]
    )
    with pytest.raises(SystemExit) as exc:
        client.main()
    assert exc.value.code == 2
    required = capsys.readouterr().err.split("the following arguments are required: ")[1].strip()
    assert required == missing


@pytest.mark.parametrize(
    ("arguments", "missing"),
    [([], "--task"), (["--task", KA_LIFT], "--env_hydra_args")],
)
def test_viser_plan_requires_recorded_task_metadata(
    arguments: list[str],
    missing: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from dextrah.deployment.play_viser import main

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "play_viser",
            "--plan",
            "plan.json",
            "--cell",
            "kuka_allegro",
            *arguments,
        ],
    )
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    required = capsys.readouterr().err.split("the following arguments are required: ")[1].strip()
    assert missing in required.split(", ")


def test_viser_main_builds_scene_from_program_metadata(
    tactile_head: Head,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dextrah.deployment import play_viser

    plan_path = tmp_path / "deployment_plan.json"
    plan_path.write_text(json.dumps(tactile_head.plan))
    tokens_path = tmp_path / "env_hydra_args.txt"
    tokens_path.write_text("env.cameras.left.flip=rotate180\n")
    checkpoint, policy_config = write_pinned_run(
        tactile_head.case.id, tmp_path, stand_in_run_tree_pins
    )

    class SceneCreated(Exception):
        pass

    def make_scene(**kwargs: object) -> None:
        assert kwargs["camera_flip_side"] == "left"
        assert kwargs["object_truth"] is False  # no --truth_port
        assert kwargs["tactile_shape"] == (5, 60, 60)
        assert kwargs["tactile_finger_names"] == tuple(
            tactile_head.case.cell.hands["primary"].tactile.anchor_link_names
        )
        assert kwargs["image_shape"] == (
            tactile_head.env.cfg.cameras["left"].img_height,
            tactile_head.env.cfg.cameras["left"].img_width,
        )
        raise SceneCreated

    monkeypatch.setattr(play_viser, "RobotViserScene", make_scene)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "play_viser",
            "--plan",
            str(plan_path),
            "--robot_host",
            "10.0.0.2",
            "--cell",
            "rizon4s_sharpa",
            "--task",
            tactile_head.case.id,
            "--env_hydra_args",
            str(tokens_path),
            "--checkpoint",
            str(checkpoint),
            "--policy_config",
            str(policy_config),
        ],
    )
    with pytest.raises(SceneCreated):
        play_viser.main()


@pytest.fixture(scope="module")
def tactile_head() -> Head:
    case = next(case for case in DEPLOY_CASES if "Visuotactile" in case.id)
    return _export(case)


@pytest.mark.parametrize(
    ("module", "required"),
    [
        ("play_viser", []),
    ],
    ids=["viser"],
)
def test_client_requires_plan(
    module: str,
    required: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    client = importlib.import_module(f"dextrah.deployment.{module}")
    monkeypatch.setattr(sys, "argv", [module, *required])
    with pytest.raises(SystemExit) as exc:
        client.main()
    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert "--plan" in error and "required" in error


@pytest.mark.parametrize(
    ("module", "required"),
    [
        ("play_viser", []),
    ],
    ids=["viser"],
)
def test_client_plan_requires_cell(
    module: str,
    required: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    client = importlib.import_module(f"dextrah.deployment.{module}")
    monkeypatch.setattr(sys, "argv", [module, *required, "--plan", "plan.json"])
    with pytest.raises(SystemExit) as exc:
        client.main()
    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert "--cell" in error and "required" in error
