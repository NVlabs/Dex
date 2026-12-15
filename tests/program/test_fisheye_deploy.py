"""The recorded fisheye task through the program launcher and the two-part camera wire."""

import copy
import struct
import time
from pathlib import Path

import numpy as np
import pytest
import zmq

from dextrah.deployment import launch
from dextrah.deployment.camera_feeds import PairedCameraFeed
from dextrah.deployment.cameras import program_cameras
from dextrah.deployment.program.launch import bind_feeds
from dextrah.deployment.program.scaffold import program_scaffold
from dextrah.deployment.program.schema import PlanSchemaError, validate_plan
from dextrah.geometry.transforms import transform_from_pose_xyzw
from dextrah.nodes.camera_rig import resolve_camera_rig
from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL
from dextrah.sensors.camera import CameraLens, OpenCvFisheyeLens, PinholeLens
from tests.checkout_env import REPO_ROOT
from tests.ports import free_ports
from tests.program.cases.rizon_sharpa_lift_distill_fisheye_wrist import CASE
from tests.program.test_program_deploy_schema import Head, _export
from tests.program.test_program_launch import (
    SHM,
    _launch,
    _program_cfg,
    _robot_cmd,
    _sim_cmd,
    _write_run,
)

# robot-control's publisher ports: config/basler/rizon_sharpa_basler{_center,}.yaml
FISHEYE_ZMQ = {"basler_center": 5583, "wrist": 5582}


@pytest.fixture(scope="module")
def head() -> Head:
    return _export(CASE)


def test_the_fabric_keeps_both_realsense_mounts_beside_the_basler(head: Head) -> None:
    """Both RealSense eyes stay mounted beside the Basler: the trained Fabric world holds a box
    at each fixed camera's cell calibration, and the robot's Kit-free rebuild of the run's cfg
    derives the same boxes."""
    boxes = head.program.graph.nodes["fabric"].cfg.camera_collisions
    cells = RIZON_SHARPA_CELL.cameras
    expected = {
        "camera_left": "basler_center",
        "camera_mount_left": "left",
        "camera_mount_center": "center",
    }
    assert set(boxes) == set(expected)
    for name, camera in expected.items():
        nominal = boxes[name]["nominal_transform"]
        np.testing.assert_allclose(
            transform_from_pose_xyzw(nominal[:3], nominal[3:]),
            np.asarray(cells[camera].robot_T_cam).reshape(4, 4),
            rtol=0,
            atol=1e-6,
        )
    robot = program_scaffold(CASE.id, "cpu", [])
    mounts = robot.cfg.fabric_camera_mounts
    rig = resolve_camera_rig(
        robot.profile.cfg.name, robot.cfg.cameras, fabric_camera_mounts=mounts, renderer_cfg=None
    )
    assert rig.collision_specs == boxes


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
    process one ``--camera_port`` per camera in plan order."""
    template = launch.load_deploy_config(str(REPO_ROOT / "configs/deploy/program_rs_sim.yaml"))
    run = _write_run(tmp_path, head)
    cfg = {
        **template,
        **{key: _program_cfg(run)[key] for key in ("wandb", "cache_root", "bind_address")},
    }
    cfg["cameras"] = dict(reversed(FISHEYE_ZMQ.items()))
    launched = _launch(cfg, "--print-plan")
    robot_flags = ("--camera_port", "basler_center=5583", "--camera_port", "wrist=5582")
    shm = cfg["robot_shm"]
    assert [line for line in launched.stdout.splitlines() if " cmd: " in line] == [
        "[launch] sim cmd: " + " ".join(_sim_cmd(run, task=CASE.id, shm=shm)),
        "[launch] robot cmd:  " + " ".join(_robot_cmd(run, *robot_flags, task=CASE.id, shm=shm)),
    ]


def test_fixed_fisheye_and_mounted_wrist_pair_is_delivered_atomically(head: Head) -> None:
    """The declared fixed+mounted pair is one feed: neither camera is staged until both have
    frames within the free-running tolerance, and then both are staged together."""
    center, wrist = free_ports(2)
    (feed,) = bind_feeds(
        head.plan, SHM, None, {"basler_center": center, "wrist": wrist},
        clock=time.time_ns, bind_address="127.0.0.1",
    )  # fmt: skip
    pushes = []
    try:
        assert isinstance(feed, PairedCameraFeed)
        assert feed.ports == ("img_left_raw", "img_wrist_raw")
        assert feed.tolerance_ns == 8_500_000
        for port in (center, wrist):
            push = zmq.Context.instance().socket(zmq.PUSH)
            push.connect(f"tcp://localhost:{port}")
            pushes.append(push)
        now = time.time_ns()

        def frame(stamp: int, fill: int) -> list[bytes]:
            return [struct.pack("<iiq", 160, 100, stamp), bytes([fill]) * (100 * 160 * 3)]

        pushes[0].send_multipart(frame(now, 23))
        deadline = time.monotonic() + 5.0
        while now not in feed.rings[0]:
            feed.rings[0].update(feed.members[0].drain())
            if now not in feed.rings[0]:
                assert time.monotonic() < deadline, "the left camera frame never arrived"
                time.sleep(0.005)
        assert feed.poll() is None
        pushes[1].send_multipart(frame(now + 3_000_000, 71))
        deadline = time.monotonic() + 5.0
        delivered = None
        while delivered is None and time.monotonic() < deadline:
            delivered = feed.poll()
            time.sleep(0.005)
        assert delivered is not None
        frames, stamp = delivered
        assert stamp == now
        assert frames["img_left_raw"].shape == frames["img_wrist_raw"].shape == (1, 100, 160, 3)
        assert np.all(frames["img_left_raw"].numpy() == 23)
        assert np.all(frames["img_wrist_raw"].numpy() == 71)
    finally:
        for push in pushes:
            push.close(linger=0)
        feed.close()
