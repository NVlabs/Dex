"""Recorded camera geometry, exact transport bindings, and publisher output-grid specs."""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

import pytest

from dextrah.deployment.cameras import bind_yaml_cameras, program_cameras
from dextrah.deployment.program.schema import PlanSchemaError, validate_plan
from dextrah.envs.rizon_sharpa.common import RS_LEFT_CAMERA, RS_RIGHT_ON_LEFT_CAMERA
from dextrah.envs.rizon_sharpa.lift.program_env_cfg import RS_WRIST_CAMERA
from dextrah.nodes.camera_rig import resolve_camera_rig
from dextrah.program.contract import raw_image_port
from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL as CELL


@pytest.fixture
def plan() -> dict[str, Any]:
    rig = {"left": RS_LEFT_CAMERA, "right": RS_RIGHT_ON_LEFT_CAMERA, "wrist": RS_WRIST_CAMERA}
    resolved = resolve_camera_rig(
        CELL.profile_cfg.name, rig, fabric_camera_mounts=(), renderer_cfg=None
    )
    cfgs, poses = resolved.source_cfgs, resolved.nominal_poses
    records = {}
    for name, stream in rig.items():
        cfg = cfgs[name]
        link, pos, quat = poses[name]
        records[raw_image_port(name)] = {
            "stream": name,
            "cell_camera": stream.camera,
            "mounted": link is not None,
            "link": link,
            "pos": list(pos),
            "quat_xyzw": list(quat),
            "height": cfg.img_height,
            "width": cfg.img_width,
            "intrinsic_matrix": [list(row) for row in cfg.intrinsic_matrix],
            "intrinsics_source_resolution": list(cfg.intrinsics_source_resolution),
            "focal_length_mm": cfg.focal_length_mm,
            "horizontal_aperture_mm": cfg.horizontal_aperture_mm,
        }
    return {
        "plan_digest": "test",
        "graph": "camera-test",
        "entry_order": [],
        "camera_pairs": [["img_left_raw", "img_right_raw"]],
        "camera_records": records,
        "processes": {
            "policy": {
                "members": [],
                "inputs": {port: f"camera.{port}" for port in records},
                "outputs": {},
                "entries": [],
                "frozen": [],
                "frozen_nominals": {},
                "privileged": False,
                "input_shapes": {p: [r["height"], r["width"], 3] for p, r in records.items()},
                "input_dtypes": {p: "torch.uint8" for p in records},
                "output_shapes": {},
                "output_dtypes": {},
                "unbatched_ports": [],
            }
        },
    }


def test_pair_plus_wrist_bindings_preserve_records(plan: dict[str, Any]) -> None:
    cameras = program_cameras(plan, CELL)
    assert [(c.stream, c.cell_camera, c.height, c.width) for c in cameras] == [
        ("left", "left", 120, 160),
        ("right", "center", 120, 160),
        ("wrist", "wrist", 100, 160),
    ]
    bindings = bind_yaml_cameras(
        {"left": 5100, "center": 5101, "wrist": 5102},
        cameras,
        CELL.profile_cfg.name,
        CELL,
        reserved={},
    )
    assert bindings == {"img_left_raw": 5100, "img_right_raw": 5101, "img_wrist_raw": 5102}
    assert cameras[2].record == plan["camera_records"]["img_wrist_raw"]


def test_camera_free_plan(plan: dict[str, Any]) -> None:
    plan["camera_pairs"], plan["camera_records"] = [], {}
    for field in ("inputs", "input_shapes", "input_dtypes"):
        plan["processes"]["policy"][field] = {}
    assert program_cameras(plan, CELL) == ()


@pytest.mark.parametrize("field", ["camera_pairs", "camera_records"])
def test_schema_field_rules(plan: dict[str, Any], field: str) -> None:
    del plan[field]
    with pytest.raises(PlanSchemaError, match=field):
        validate_plan(plan, source="test")


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda r: r["pos"].__setitem__(0, r["pos"][0] + 0.01), "pose/link"),
        (lambda r: r.__setitem__("cell_camera", "center"), "cell camera"),
        (lambda r: r["intrinsic_matrix"][0].__setitem__(0, 100.0), "intrinsic_matrix"),
    ],
)
def test_recalibration_refused(
    plan: dict[str, Any], change: Callable[[dict[str, Any]], None], message: str
) -> None:
    change(plan["camera_records"]["img_left_raw"])
    with pytest.raises(ValueError, match=message):
        program_cameras(plan, CELL)


def test_program_cell_key_selects_among_identical_calibrations(plan: dict[str, Any]) -> None:
    cell = CELL.replace(cameras={**CELL.cameras, "duplicate": CELL.cameras["left"]})
    cameras = program_cameras(plan, cell)
    assert cameras[0].cell_camera == "left"
    plan["camera_records"]["img_left_raw"]["cell_camera"] = "duplicate"
    assert program_cameras(plan, cell)[0].cell_camera == "duplicate"


def test_pinhole_record_is_preserved(plan: dict[str, Any]) -> None:
    for record in plan["camera_records"].values():
        record["intrinsic_matrix"] = record["intrinsics_source_resolution"] = None
    cameras = program_cameras(plan, CELL)
    assert all(camera.record["intrinsic_matrix"] is None for camera in cameras)


@pytest.mark.parametrize(
    "binding, message",
    [
        ({"transport": "shm"}, "transport"),
        ({"left_port": 5100}, "left_port is retired"),
        ({"input_resolution": [160, 120]}, "input_resolution"),
        ({"left": True}, "integer"),
        ({"left": 0}, "integer"),
        ({"left": 65536}, "integer"),
        ({"left": 5100, "center": 5100, "wrist": 5102}, "collides"),
        (
            {"left": 5100, "center": 5101, "wrist": 5102},
            "collides with tactile",
        ),
    ],
)
def test_yaml_refusals(plan: dict[str, Any], binding: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        bind_yaml_cameras(
            binding,
            program_cameras(plan, CELL),
            CELL.profile_cfg.name,
            CELL,
            reserved={"tactile": 5102},
        )


def test_yaml_cameras_refused_for_a_plan_that_streams_no_camera() -> None:
    with pytest.raises(ValueError, match="cameras: the plan streams no camera"):
        bind_yaml_cameras(
            {"left": 5100},
            (),
            CELL.profile_cfg.name,
            CELL,
            reserved={},
        )
    assert bind_yaml_cameras({}, (), CELL.profile_cfg.name, CELL, reserved={}) == {}


def test_yaml_reports_all_problems(plan: dict[str, Any]) -> None:
    cameras = program_cameras(plan, CELL)
    with pytest.raises(ValueError) as exc:
        bind_yaml_cameras(
            {"left": False, "top": 9000},
            cameras,
            CELL.profile_cfg.name,
            CELL,
            reserved={},
        )
    message = str(exc.value)
    assert all(part in message for part in ("center", "wrist", "integer", "top"))


@pytest.mark.parametrize(
    "pair, message",
    [
        (["img_left_raw", "img_left_raw"], "two pair slots"),
        (["img_right_raw", "img_left_raw"], "earlier camera"),
        (["img_left_raw", "img_wrist_raw"], "unequal render sizes"),
        (["img_left_raw", "img_top_raw"], "undeclared camera"),
    ],
)
def test_invalid_plan_pairs(plan: dict[str, Any], pair: list[str], message: str) -> None:
    plan["camera_pairs"] = [pair]
    with pytest.raises(PlanSchemaError, match=message):
        validate_plan(plan, source="test")


def test_record_port_coverage_is_exact(plan: dict[str, Any]) -> None:
    record = plan["camera_records"].pop("img_wrist_raw")
    plan["camera_records"]["img_unused_raw"] = copy.deepcopy(record)
    with pytest.raises(PlanSchemaError) as exc:
        validate_plan(plan, source="test")
    assert "no record for port 'img_wrist_raw'" in str(exc.value)
    assert "undeclared camera port 'img_unused_raw'" in str(exc.value)


def test_arbitrary_stream_name_is_recorded_not_host_selected(plan: dict[str, Any]) -> None:
    old, new = "img_left_raw", "img_overhead_raw"
    plan["camera_records"] = {
        new if port == old else port: record for port, record in plan["camera_records"].items()
    }
    plan["camera_records"][new]["stream"] = "overhead"
    plan["camera_pairs"][0][0] = new
    proc = plan["processes"]["policy"]
    for key in ("inputs", "input_shapes", "input_dtypes"):
        proc[key][new] = proc[key].pop(old)
    cameras = program_cameras(plan, CELL)
    assert cameras[0].port == new and cameras[0].cell_camera == "left"


def test_two_streams_cannot_share_one_cell_camera(plan: dict[str, Any]) -> None:
    record = copy.deepcopy(plan["camera_records"]["img_left_raw"])
    record["stream"] = "duplicate"
    plan["camera_records"]["img_duplicate_raw"] = record
    proc = plan["processes"]["policy"]
    for key in ("inputs", "input_shapes", "input_dtypes"):
        proc[key]["img_duplicate_raw"] = proc[key]["img_left_raw"]
    with pytest.raises(ValueError, match="img_duplicate_raw.*img_left_raw.*same cell camera"):
        program_cameras(plan, CELL)


def test_camera_record_checks_every_process_consumer(plan: dict[str, Any]) -> None:
    plan["processes"]["second"] = copy.deepcopy(plan["processes"]["policy"])
    plan["processes"]["policy"]["input_shapes"]["img_left_raw"] = [12, 16, 3]
    with pytest.raises(PlanSchemaError, match="img_left_raw.*policy.*input shape"):
        validate_plan(plan, source="test")


def test_program_pose_remains_exact(plan: dict[str, Any]) -> None:
    plan["camera_records"]["img_left_raw"]["pos"][0] += 0.001
    with pytest.raises(ValueError, match="img_left_raw.*pose/link differs"):
        program_cameras(plan, CELL)
