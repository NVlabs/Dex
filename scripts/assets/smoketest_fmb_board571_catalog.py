#!/usr/bin/env python3
"""Batched Isaac settle/contact sweep for every board571 catalog relation.

Run from the repository root inside the framework GPU container::

    PYTHONPATH=$PWD/src python scripts/assets/smoketest_fmb_board571_catalog.py \
      --source-root hf://datasets/nvidia/dex-assets@<40-hex-commit>/objects/fmb_objects \
      --device cuda:0 --report /tmp/fmb_board571_sweep.json

``--source-root`` names the pinned ``fmb_objects`` tree the board and pegs are read from
(fetched on a cache miss).

One isolated board/peg pair is authored per relation above a shared static
table plane. The board slots are through-holes, so this support surface at the
board bottom is part of a valid seated-pose test. The first phase lets every
catalog seat settle under gravity and reports lateral drift, physical rest Z,
and board contact. The second phase forces every peg into board material and
requires a contact response, independently verifying all SDF collision meshes.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import traceback
from pathlib import Path
from typing import TYPE_CHECKING

from isaaclab.app import AppLauncher

if TYPE_CHECKING:
    import torch


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settle-steps", type=int, default=240)
    parser.add_argument("--forced-contact-steps", type=int, default=20)
    parser.add_argument("--max-lateral-drift-m", type=float, default=0.003)
    parser.add_argument("--max-angle-drift-deg", type=float, default=3.0)
    parser.add_argument("--forced-contact-threshold-n", type=float, default=0.1)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--source-root", required=True)
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(headless=True)
    return parser


ARGS = _parser().parse_args()
APP_LAUNCHER = AppLauncher(ARGS)
SIMULATION_APP = APP_LAUNCHER.app


def _quat_angle_deg(initial: "torch.Tensor", final: "torch.Tensor") -> "torch.Tensor":
    import torch

    dot = torch.sum(initial * final, dim=-1).abs().clamp(max=1.0)
    return 2.0 * torch.acos(dot) * (180.0 / math.pi)


def _make_pair(
    relation: object,
    manipulated_asset: object,
    fixture_asset: object,
    case_id: int,
) -> tuple[object, object, object]:
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObject, RigidObjectCfg
    from isaaclab.sensors import ContactSensor, ContactSensorCfg

    from dextrah.compat.isaaclab_cfg import (
        ArticulationRootPropertiesCfg,
        CollisionPropertiesCfg,
        RigidBodyPropertiesCfg,
    )

    case_path = f"/World/FmbCase_{case_id:02d}"
    origin = ((case_id % 6) * 0.35, (case_id // 6) * 0.35, 0.0)
    sim_utils.create_prim(case_path, "Xform")

    board_path = f"{case_path}/board"
    board = RigidObject(
        RigidObjectCfg(
            prim_path=board_path,
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(fixture_asset.usd_path),
                activate_contact_sensors=True,
                rigid_props=RigidBodyPropertiesCfg(
                    kinematic_enabled=True,
                    disable_gravity=True,
                ),
                collision_props=CollisionPropertiesCfg(
                    collision_enabled=True,
                    contact_offset=0.002,
                    rest_offset=0.0,
                ),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=origin,
                rot=fixture_asset.canonical_quat_xyzw,
            ),
        )
    )

    relative = relation.object_position_in_fixture_m
    peg_position = tuple(origin[axis] + relative[axis] for axis in range(3))
    peg_path = f"{case_path}/peg"
    peg = RigidObject(
        RigidObjectCfg(
            prim_path=peg_path,
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(manipulated_asset.usd_path),
                activate_contact_sensors=True,
                rigid_props=RigidBodyPropertiesCfg(
                    kinematic_enabled=False,
                    disable_gravity=False,
                    enable_gyroscopic_forces=True,
                    solver_position_iteration_count=8,
                    solver_velocity_iteration_count=0,
                    sleep_threshold=0.005,
                    stabilization_threshold=0.0025,
                    max_depenetration_velocity=1000.0,
                ),
                articulation_props=ArticulationRootPropertiesCfg(articulation_enabled=False),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=peg_position,
                rot=relation.object_quat_in_fixture_xyzw,
            ),
        )
    )
    sensor = ContactSensor(
        ContactSensorCfg(
            prim_path=board_path,
            update_period=0.0,
            history_length=1,
            debug_vis=False,
            filter_prim_paths_expr=[peg_path],
        )
    )
    return board, peg, sensor


def _step(
    sim: object,
    boards: list[object],
    pegs: list[object],
    sensors: list[object],
    dt: float,
) -> None:
    for entity in (*boards, *pegs):
        entity.write_data_to_sim()
    sim.step(render=False)
    for entity in (*boards, *pegs):
        entity.update(dt)
    for sensor in sensors:
        sensor.update(dt, force_recompute=True)


def _contact_magnitudes(sensors: list[object]) -> "torch.Tensor":
    import torch

    magnitudes = []
    for sensor in sensors:
        force_matrix = sensor.data.force_matrix_w
        if force_matrix is None:
            raise RuntimeError("board contact sensor has no filtered force matrix")
        magnitudes.append(torch.linalg.vector_norm(force_matrix.torch, dim=-1).amax())
    return torch.stack(magnitudes)


def run() -> list[dict[str, object]]:
    import isaaclab.sim as sim_utils
    import torch

    from dextrah.assets.fmb_objects import FMB_CATALOG_PATH
    from dextrah.assets.mesh_catalog import load_mesh_asset_catalog
    from dextrah.assets.tree_paths import FMB_OBJECTS_TREE
    from dextrah.assets.trees import bind_trees

    bind_trees({FMB_OBJECTS_TREE: ARGS.source_root}, pinned_by="--source-root")
    catalog = load_mesh_asset_catalog(FMB_CATALOG_PATH)
    assets = {asset.name: asset for asset in catalog.assets}
    # the shipped catalog also holds the suite-2 fixtures (test-tube rack, shelf, stator,
    # socket): the sweep selects the board571 relations by fixture and then checks their count
    relations = [relation for relation in catalog.insertions if relation.fixture == "board571"]
    if len(relations) != 18:
        raise AssertionError(f"expected 18 board571 relations, found {len(relations)}")

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1.0 / 120.0, device=ARGS.device))
    from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane

    # board571 is 50 mm thick and every catalog board origin is at world Z=0.
    # Its slots are through-holes; the real KA table supports the seated peg at
    # the board's bottom face, Z=-25 mm.
    spawn_ground_plane(
        prim_path="/World/FmbTableSupport",
        cfg=GroundPlaneCfg(color=(0.35, 0.35, 0.35), size=(3.0, 3.0)),
        translation=(0.0, 0.0, -0.025),
    )
    boards: list[object] = []
    pegs: list[object] = []
    sensors: list[object] = []
    for case_id, relation in enumerate(relations):
        board, peg, sensor = _make_pair(
            relation,
            assets[relation.manipulated_object],
            assets[relation.fixture],
            case_id,
        )
        boards.append(board)
        pegs.append(peg)
        sensors.append(sensor)

    sim.reset()
    dt = sim.get_physics_dt()
    initial_pose = torch.cat([peg.data.root_pose_w.torch.clone() for peg in pegs])
    peak_seat_contact = torch.zeros(len(relations), device=sim.device)
    for _ in range(ARGS.settle_steps):
        _step(sim, boards, pegs, sensors, dt)
        peak_seat_contact = torch.maximum(peak_seat_contact, _contact_magnitudes(sensors))

    final_pose = torch.cat([peg.data.root_pose_w.torch.clone() for peg in pegs])
    final_board_pose = torch.cat([board.data.root_pose_w.torch.clone() for board in boards])
    final_velocity = torch.cat([peg.data.root_vel_w.torch.clone() for peg in pegs])
    position_delta = final_pose[:, :3] - initial_pose[:, :3]
    settled_position_in_fixture = final_pose[:, :3] - final_board_pose[:, :3]
    position_drift = torch.linalg.vector_norm(position_delta, dim=-1)
    lateral_drift = torch.linalg.vector_norm(position_delta[:, :2], dim=-1)
    angle_drift = _quat_angle_deg(initial_pose[:, 3:7], final_pose[:, 3:7])

    zero_velocity = torch.zeros((1, 6), device=sim.device)
    forced_peak_contact = torch.zeros(len(relations), device=sim.device)
    for _ in range(ARGS.forced_contact_steps):
        for board, peg in zip(boards, pegs, strict=True):
            forced_pose = board.data.root_pose_w.torch.clone()
            # Offset from the center slot into the solid web between the
            # center/right and center/top openings. This avoids a narrow peg
            # falling through a neighboring hole during the collision check.
            forced_pose[:, 0] += 0.03
            forced_pose[:, 1] += 0.035
            forced_pose[:, 2] += 0.01
            peg.write_root_pose_to_sim_index(root_pose=forced_pose)
            peg.write_root_velocity_to_sim_index(root_velocity=zero_velocity)
        _step(sim, boards, pegs, sensors, dt)
        forced_peak_contact = torch.maximum(forced_peak_contact, _contact_magnitudes(sensors))

    failures: list[str] = []
    results: list[dict[str, object]] = []
    for index, relation in enumerate(relations):
        result = {
            "relation": relation.name,
            "asset": relation.manipulated_object,
            "position_delta_m": position_delta[index].cpu().tolist(),
            "position_drift_m": float(position_drift[index]),
            "lateral_drift_m": float(lateral_drift[index]),
            "vertical_delta_m": float(position_delta[index, 2]),
            "settled_position_in_fixture_m": settled_position_in_fixture[index].cpu().tolist(),
            "physical_rest_z_m": float(settled_position_in_fixture[index, 2]),
            "angle_drift_deg": float(angle_drift[index]),
            "final_linear_speed_m_s": float(torch.linalg.vector_norm(final_velocity[index, :3])),
            "final_angular_speed_rad_s": float(torch.linalg.vector_norm(final_velocity[index, 3:])),
            "peak_seated_contact_n": float(peak_seat_contact[index]),
            "peak_forced_contact_n": float(forced_peak_contact[index]),
        }
        results.append(result)
        print(json.dumps(result, sort_keys=True))
        if result["lateral_drift_m"] > ARGS.max_lateral_drift_m:
            failures.append(f"{relation.name}: lateral drift {result['lateral_drift_m']:.6f} m")
        if result["angle_drift_deg"] > ARGS.max_angle_drift_deg:
            failures.append(f"{relation.name}: angle drift {result['angle_drift_deg']:.3f} deg")
        if result["peak_forced_contact_n"] <= ARGS.forced_contact_threshold_n:
            failures.append(
                f"{relation.name}: forced contact only {result['peak_forced_contact_n']:.6f} N"
            )

    if ARGS.report is not None:
        ARGS.report.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"report: {ARGS.report}")
    if failures:
        raise AssertionError("FMB board571 sweep failed:\n" + "\n".join(failures))
    print(f"FMB board571 catalog sweep passed: {len(results)}/18 relations")
    return results


if __name__ == "__main__":
    try:
        run()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        # Kit's shutdown handler can normalize an uncaught exception to exit 0.
        os._exit(1)
    else:
        SIMULATION_APP.close()
