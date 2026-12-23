"""The recorded fisheye camera through the deployment plan and the program launcher."""

import copy
from pathlib import Path

import pytest

from dextrah.deployment import launch
from dextrah.deployment.cameras import program_cameras
from dextrah.deployment.program.schema import PlanSchemaError, validate_plan
from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL
from dextrah.sensors.camera import CameraLens, OpenCvFisheyeLens, PinholeLens
from tests.checkout_env import REPO_ROOT
from tests.program.cases.rizon_sharpa_fixed_camera_clutter_lift import CASE
from tests.program.test_program_deploy_schema import Head, _export
from tests.program.test_program_launch import (
    _launch,
    _program_cfg,
    _robot_cmd,
    _sim_cmd,
    _write_run,
)

# robot-control's publisher port: config/basler/rizon_sharpa_basler_center.yaml
FISHEYE_ZMQ = {"basler_center": 5583}


@pytest.fixture(scope="module")
def head() -> Head:
    return _export(CASE)


def test_saved_fisheye_calibration_cannot_be_removed_or_changed(head: Head) -> None:
    plan = copy.deepcopy(head.plan)
    record = plan["camera_records"]["img_left_raw"]
    assert "fisheye" in record
    record["fisheye"]["coefficients"][0] += 1e-4
    with pytest.raises(ValueError, match="recorded lens differs from cell camera 'basler_center'"):
        program_cameras(plan, RIZON_SHARPA_CELL)
    del record["fisheye"]
    with pytest.raises(ValueError, match="recorded lens differs from cell camera 'basler_center'"):
        program_cameras(plan, RIZON_SHARPA_CELL)


@pytest.mark.parametrize(
    "lens",
    [PinholeLens(), OpenCvFisheyeLens((0.0, 0.0, 0.0, 0.0), 190.0)],
    ids=["pinhole", "other-coefficients"],
)
def test_a_cell_lens_other_than_the_recorded_one_has_named_error(
    head: Head, lens: CameraLens
) -> None:
    cell = copy.deepcopy(RIZON_SHARPA_CELL)
    cell.cameras["basler_center"].lens = lens
    with pytest.raises(ValueError, match="recorded lens differs from cell camera 'basler_center'"):
        program_cameras(head.plan, cell)


@pytest.mark.parametrize(
    "lens",
    [
        None,
        {},
        {"coefficients": [0, 0, 0, 0]},
        {"coefficients": [0, 0, 0], "max_fov_deg": 190},
        {"coefficients": [0, 0, 0, 0], "max_fov_deg": float("nan")},
    ],
)
def test_malformed_lens_is_refused_by_schema(head: Head, lens: dict[str, object] | None) -> None:
    plan = copy.deepcopy(head.plan)
    plan["camera_records"]["img_left_raw"]["fisheye"] = lens
    with pytest.raises(PlanSchemaError, match="fisheye|four finite|max_fov_deg"):
        validate_plan(plan, source="test")


@pytest.mark.parametrize("resolution", [5, [10**400, 1]], ids=["not-a-pair", "past-float-range"])
def test_malformed_recorded_resolution_is_refused_by_schema(head: Head, resolution: object) -> None:
    plan = copy.deepcopy(head.plan)
    plan["camera_records"]["img_left_raw"]["intrinsics_source_resolution"] = resolution
    with pytest.raises(PlanSchemaError, match="positive integer width and height"):
        validate_plan(plan, source="test")


def test_rs_sim_template_launches_the_fisheye_run_over_the_camera_wire(
    head: Head, tmp_path: Path
) -> None:
    """The RS sim template, its cameras block keyed by the run's cell cameras, gives the robot
    process the fisheye's ``--camera_port`` by its cell camera key."""
    template = launch.load_deploy_config(str(REPO_ROOT / "configs/deploy/program_rs_sim.yaml"))
    run = _write_run(tmp_path, head)
    cfg = {
        **template,
        **{key: _program_cfg(run)[key] for key in ("wandb", "cache_root", "bind_address")},
    }
    cfg["cameras"] = FISHEYE_ZMQ
    launched = _launch(cfg, "--print-plan")
    robot_flags = ("--camera_port", "basler_center=5583")
    shm = cfg["robot_shm"]
    assert [line for line in launched.stdout.splitlines() if " cmd: " in line] == [
        "[launch] sim cmd: " + " ".join(_sim_cmd(run, task=CASE.id, shm=shm)),
        "[launch] robot cmd:  " + " ".join(_robot_cmd(run, *robot_flags, task=CASE.id, shm=shm)),
    ]
