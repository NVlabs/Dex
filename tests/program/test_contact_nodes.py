"""Program contact sensing, reset and reward behavior on CPU.

Recorded sensors serve explicit force matrices. Independent sensor configurations
and force arithmetic provide the expected readings; the GPU probe uses a live scene.
"""

import importlib.util
import inspect
import os
import subprocess
import sys
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import TypedDict

import isaaclab.sensors  # type: ignore[reportMissingImports]  # Supplied by the test runtime.
import pytest
import torch
from dex_tensors.engine import Graph, GraphError, NodeCfg, Tick, build, external

from dextrah.nodes.contact import (
    ContactBinaryNodeCfg,
    ContactForcePenaltyNodeCfg,
    ContactForcesObsNodeCfg,
    ContactPenaltyNodeCfg,
    ContactSensorSourceNode,
    ContactSensorSourceNodeCfg,
    FingertipPosContactFlatNodeCfg,
    HandAuxNodeCfg,
    expand_body_pattern,
    fixture_contact_path,
)
from dextrah.nodes.fixture import FixtureSourceNode, board_prim_regex
from dextrah.physics.backend import PhysicsBackend
from dextrah.program.bases import Info
from dextrah.robots.cell import RobotCellCfg, active_hand
from dextrah.robots.kuka_allegro.cell import KUKA_ALLEGRO_CELL
from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL
from dextrah.sensors.contact import resolve_rigid_body_filter_paths_from_usd
from dextrah.tasks.nodes.rewards import RewardAggregatorNodeCfg
from tests.program.fakes import fake_contact_sensor

N = 4
INFO = Info(N, "cpu")
THRESHOLD = 0.1
OBJECT_PATH = "/World/envs/env_.*/object/reposing_obj"
TARGET_PATH = "/World/envs/env_.*/board/board"
RECEPTACLE_FILTERS = ("/World/envs/env_.*/Robot/.*", OBJECT_PATH)
ROBOT = "Robot"

# Plain body names and alternations exercise both sensor-path forms:
# the RS fingers use ``(DP|elastomer)`` alternations that expand to two sensors.
KA_BODIES = {
    "index": "index_link_3",
    "middle": "middle_link_3",
    "palm": "palm_link",
    "ring": "ring_link_3",
    "thumb": "thumb_link_3",
}
RS_BODIES = {
    "palm": "right_hand_C_MC",
    "index": "right_index_(DP|elastomer)",
    "middle": "right_middle_(DP|elastomer)",
    "pinky": "right_pinky_(DP|elastomer)",
    "ring": "right_ring_(DP|elastomer)",
    "thumb": "right_thumb_(DP|elastomer)",
}
RIGS = {"kuka_allegro": (ROBOT, KA_BODIES), "rizon_sharpa": (ROBOT, RS_BODIES)}


@contextmanager
def no_host_sync() -> Iterator[None]:
    """Forbid explicit and implicit tensor-to-host conversions during a stage."""

    def refused(self: torch.Tensor, *args, **kwargs) -> None:
        raise AssertionError("tensor-to-host synchronization")

    with pytest.MonkeyPatch.context() as patch:
        for name in ("item", "cpu", "tolist", "numpy", "__bool__", "__float__", "__int__"):
            patch.setattr(torch.Tensor, name, refused)
        yield


class RecordingContactSensor:
    """Isaac Lab's ``ContactSensor`` stand-in: keeps the cfg, serves one force matrix."""

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.data = SimpleNamespace(force_matrix_w=None, normal_force_matrix_w=None)


@pytest.fixture
def recording_sensors(monkeypatch: pytest.MonkeyPatch) -> type[RecordingContactSensor]:
    monkeypatch.setattr(isaaclab.sensors, "ContactSensor", RecordingContactSensor)
    return RecordingContactSensor


def _matrices(
    sensors: dict[str, RecordingContactSensor], *, seed: int, filters_m: int = 1
) -> dict[str, torch.Tensor]:
    """One ``(N, 1, M, 3)`` force matrix per sensor key; every other sensor group
    (a finger with all of its expanded bodies, the target, the receptacle) is left
    at zero for the first half of the envs so the contact count varies across envs
    and fingers."""
    generator = torch.Generator().manual_seed(seed)
    groups = sorted({key.rsplit("_", 1)[0] for key in sensors})
    matrices = {}
    for key in sorted(sensors):
        m = filters_m if key.startswith("contact_receptacle") else 1
        matrix = torch.randn(N, 1, m, 3, generator=generator)
        if groups.index(key.rsplit("_", 1)[0]) % 2 == 1:
            matrix[: N // 2] = 0.0
        matrices[key] = matrix
    return matrices


def _load(sensors: dict[str, RecordingContactSensor], matrices: dict[str, torch.Tensor]) -> None:
    for key, sensor in sensors.items():
        sensor.data = fake_contact_sensor(matrices[key].clone()).data


class ContactOptions(TypedDict, total=False):
    target_object_contact_path: str
    compute_receptacle_unwanted_contact: bool
    receptacle_contact_filter_paths: tuple[str, ...] | list[str]


def contact_fixture(
    *,
    robot: str,
    bodies: dict[str, str],
    matrices: dict[str, torch.Tensor] | None = None,
    seed: int = 0,
    filters_m: int = 1,
    target_object_contact_path: str | None = None,
    compute_receptacle_unwanted_contact: bool = False,
    receptacle_contact_filter_paths: tuple[str, ...] | list[str] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, RecordingContactSensor], dict[str, torch.Tensor]]:
    """Expected sensor wiring and force sums for the two explicit test rigs."""
    from isaaclab.sensors import ContactSensorCfg

    paths: dict[str, tuple[str, list[str]]] = {}
    groups: dict[str, list[str]] = {}
    for finger, pattern in bodies.items():
        if "(DP|elastomer)" in pattern:
            concrete = [pattern.replace("(DP|elastomer)", suffix) for suffix in ("DP", "elastomer")]
        else:
            assert "(" not in pattern
            concrete = [pattern]
        groups[finger] = []
        for index, body in enumerate(concrete):
            key = f"contact_{finger}_{index}"
            groups[finger].append(key)
            paths[key] = (f"/World/envs/env_.*/{robot}/{body}", [OBJECT_PATH])
    if target_object_contact_path is not None:
        paths["contact_target"] = (target_object_contact_path, [OBJECT_PATH])
    if compute_receptacle_unwanted_contact:
        assert target_object_contact_path is not None
        assert receptacle_contact_filter_paths is not None
        paths["contact_receptacle_unwanted_0"] = (
            target_object_contact_path,
            list(receptacle_contact_filter_paths),
        )
    sensors = {
        key: RecordingContactSensor(
            ContactSensorCfg(
                prim_path=prim,
                filter_prim_paths_expr=filters,
                update_period=0.0,
                history_length=1,
                debug_vis=False,
            )
        )
        for key, (prim, filters) in paths.items()
    }
    if matrices is None:
        matrices = _matrices(sensors, seed=seed, filters_m=filters_m)
    expected = {}
    for finger, keys in groups.items():
        readings = [matrices[key].sum(dim=(1, 2)) for key in keys]
        expected[f"contact_force_{finger}"] = torch.stack(readings).sum(dim=0)
    magnitudes = torch.stack(
        [
            torch.linalg.vector_norm(expected[f"contact_force_{finger}"], dim=-1)
            for finger in bodies
        ],
        dim=1,
    )
    expected["fingertip_contact_forces"] = magnitudes
    count = (magnitudes > THRESHOLD).float().sum(dim=1)
    expected["num_fingers_in_contact"] = count
    expected["num_fingers_in_contact_obs"] = count[:, None]
    target = torch.zeros(N, 3)
    if target_object_contact_path is not None:
        target = -matrices["contact_target"].sum(dim=(1, 2))
    expected["object_target_contact_force"] = target
    expected["object_target_contact_scalar"] = torch.linalg.vector_norm(target, dim=-1)
    if compute_receptacle_unwanted_contact:
        matrix = matrices["contact_receptacle_unwanted_0"]
        scalar = torch.linalg.vector_norm(matrix, dim=-1).sum(dim=(1, 2))
        expected["receptacle_unwanted_contact_force"] = matrix.sum(dim=(1, 2))
        expected["receptacle_unwanted_contact_scalar"] = scalar
        expected["receptacle_unwanted_contact_obs"] = scalar[:, None]
    return expected, sensors, matrices


def _assert_equal_outputs(
    actual: dict[str, torch.Tensor], expected: dict[str, torch.Tensor]
) -> None:
    assert sorted(actual) == sorted(expected)
    for name, value in expected.items():
        torch.testing.assert_close(actual[name], value, rtol=0, atol=0, msg=name)


def contact_cfg(*, robot: str, bodies: dict[str, str], **overrides) -> ContactSensorSourceNodeCfg:
    values = dict(
        finger_bodies=bodies,
        robot_prim_name=robot,
        manipulated_object_contact_path=OBJECT_PATH,
        contact_force_threshold=THRESHOLD,
        expected_manipulated_object_filter_count=1,  # the fake matrices carry one filtered body (M = 1)
    )
    values.update(overrides)
    return ContactSensorSourceNodeCfg(**values)


def _output_names(cfg: ContactSensorSourceNodeCfg) -> list[str]:
    names = [
        "fingertip_contact_forces",
        "num_fingers_in_contact",
        "num_fingers_in_contact_obs",
        "object_target_contact_scalar",
        "object_target_contact_force",
        *(f"contact_force_{finger}" for finger in cfg.finger_bodies),
    ]
    if cfg.compute_receptacle_unwanted_contact:
        names += [
            "receptacle_unwanted_contact_force",
            "receptacle_unwanted_contact_scalar",
            "receptacle_unwanted_contact_obs",
        ]
    return names


def program_outputs(node: ContactSensorSourceNode) -> dict[str, torch.Tensor]:
    """Pull every output — the refresh is lazy, so the pull is the stage under the guard."""
    with no_host_sync():
        return {name: getattr(node, name).clone() for name in _output_names(node.cfg)}


def program_contact_graph(
    cfg: ContactSensorSourceNodeCfg,
    matrices: dict[str, torch.Tensor],
    *,
    backend: PhysicsBackend = PhysicsBackend.PHYSX,
) -> tuple[
    Graph, ContactSensorSourceNode, dict[str, RecordingContactSensor], Tick, dict[str, torch.Tensor]
]:
    """Build, run setup_scene with the recorder, load the matrices, reset, tick and pull once."""
    env = SimpleNamespace(
        num_envs=N,
        device="cpu",
        physics_backend=backend,
        scene=SimpleNamespace(sensors={}),
    )
    with build("contact", info=INFO) as graph:
        tick = Tick()
        node = cfg.make(env, refresh_on=tick.tick)
    node.setup_scene()
    _load(env.scene.sensors, matrices)
    with no_host_sync():
        graph.reset()
        tick.step()
    return graph, node, env.scene.sensors, tick, program_outputs(node)


@pytest.mark.parametrize("backend", list(PhysicsBackend))
def test_contact_readers_preserve_backend_force_semantics(
    recording_sensors: type[RecordingContactSensor], backend: PhysicsBackend
) -> None:
    """Friction affects Newton's vectors and penalties, but not PhysX's normal readings."""
    cfg = contact_cfg(
        robot=ROBOT,
        bodies={"index": "index_tip"},
        target_object_contact_path=TARGET_PATH,
        compute_receptacle_unwanted_contact=True,
        receptacle_contact_filter_paths=RECEPTACLE_FILTERS,
        expected_receptacle_filter_count=2,
    )
    matrices = {
        "contact_index_0": torch.tensor([0.0, 0.0, 3.0]).repeat(N, 1, 1, 1),
        "contact_target": torch.tensor([0.0, 0.0, 3.0]).repeat(N, 1, 1, 1),
        "contact_receptacle_unwanted_0": torch.tensor([[0.0, 0.0, 3.0], [0.0, 0.0, -3.0]]).repeat(
            N, 1, 1, 1
        ),
    }
    _, node, sensors, tick, _ = program_contact_graph(cfg, matrices, backend=backend)
    for sensor in sensors.values():
        sensor.data.force_matrix_w = sensor.data.normal_force_matrix_w + torch.tensor(
            [4.0, 0.0, 0.0]
        )
    tick.step()
    outputs = program_outputs(node)
    expected = torch.tensor([0.0, 0.0, 3.0] if backend == PhysicsBackend.PHYSX else [4.0, 0.0, 3.0])
    torch.testing.assert_close(outputs["contact_force_index"], expected.repeat(N, 1))
    torch.testing.assert_close(outputs["object_target_contact_force"], -expected.repeat(N, 1))
    magnitude = 3.0 if backend == PhysicsBackend.PHYSX else 5.0
    torch.testing.assert_close(outputs["fingertip_contact_forces"], torch.full((N, 1), magnitude))
    torch.testing.assert_close(
        outputs["receptacle_unwanted_contact_scalar"], torch.full((N,), 2 * magnitude)
    )


def _assert_same_sensors(program: dict, expected: dict) -> None:
    """Same scene keys and, per key, the same ``ContactSensorCfg`` in EVERY field
    (paths, ``update_period``, ``history_length``, ``debug_vis``, the tracking
    switches…): the fake serves the matrices, so only the cfg says how the real
    sensor would sample."""
    assert sorted(program) == sorted(expected)
    for key, sensor in program.items():
        assert sensor.cfg.to_dict() == expected[key].cfg.to_dict(), key


# ── source force readings ───────────────────────────────────────────────────


@pytest.mark.parametrize("rig", sorted(RIGS))
def test_source_node_per_finger_forces_and_counts(rig: str, recording_sensors) -> None:
    robot, bodies = RIGS[rig]
    expected, expected_sensors, matrices = contact_fixture(
        robot=robot, bodies=bodies, target_object_contact_path=TARGET_PATH
    )
    _, _, sensors, _, actual = program_contact_graph(
        contact_cfg(robot=robot, bodies=bodies, target_object_contact_path=TARGET_PATH), matrices
    )
    _assert_same_sensors(sensors, expected_sensors)
    # the RS alternations expand to two sensors per finger, the palm to one
    per_finger = {f: sum(1 for k in sensors if k.startswith(f"contact_{f}_")) for f in bodies}
    assert per_finger == (
        {f: 1 for f in bodies}
        if rig == "kuka_allegro"
        else {"palm": 1, "index": 2, "middle": 2, "pinky": 2, "ring": 2, "thumb": 2}
    )
    _assert_equal_outputs(actual, expected)
    assert actual["fingertip_contact_forces"].shape == (N, len(bodies))
    assert actual["num_fingers_in_contact_obs"].shape == (N, 1)
    assert (actual["num_fingers_in_contact"] > 0).any() and (
        actual["num_fingers_in_contact"] < len(bodies)
    ).any()


def test_source_node_target_force_is_the_negated_board_reading(recording_sensors) -> None:
    robot, bodies = RIGS["kuka_allegro"]
    expected, _, matrices = contact_fixture(
        robot=robot, bodies=bodies, target_object_contact_path=TARGET_PATH, seed=3
    )
    _, _, sensors, _, actual = program_contact_graph(
        contact_cfg(robot=robot, bodies=bodies, target_object_contact_path=TARGET_PATH), matrices
    )
    board_reading = matrices["contact_target"].sum(dim=(1, 2))
    torch.testing.assert_close(
        actual["object_target_contact_force"], -board_reading, rtol=0, atol=0
    )
    torch.testing.assert_close(
        actual["object_target_contact_scalar"], torch.norm(board_reading, dim=-1), rtol=0, atol=0
    )
    _assert_equal_outputs(actual, expected)
    assert sensors["contact_target"].cfg.prim_path == TARGET_PATH
    assert list(sensors["contact_target"].cfg.filter_prim_paths_expr) == [OBJECT_PATH]


def test_source_node_without_target_path_publishes_zero_target_outputs(recording_sensors) -> None:
    robot, bodies = RIGS["rizon_sharpa"]
    expected, _, matrices = contact_fixture(robot=robot, bodies=bodies, seed=5)
    _, _, sensors, _, actual = program_contact_graph(
        contact_cfg(robot=robot, bodies=bodies), matrices
    )
    assert "contact_target" not in sensors
    assert torch.equal(actual["object_target_contact_force"], torch.zeros(N, 3))
    assert torch.equal(actual["object_target_contact_scalar"], torch.zeros(N))
    _assert_equal_outputs(actual, expected)


def test_source_node_receptacle_scalar_sums_magnitudes_so_opposing_pushes_do_not_cancel(
    recording_sensors,
) -> None:
    robot, bodies = RIGS["kuka_allegro"]
    receptacle = ContactOptions(
        target_object_contact_path=TARGET_PATH,
        compute_receptacle_unwanted_contact=True,
        receptacle_contact_filter_paths=RECEPTACLE_FILTERS,
    )
    expected, expected_sensors, matrices = contact_fixture(
        robot=robot,
        bodies=bodies,
        seed=7,
        filters_m=len(RECEPTACLE_FILTERS),
        **receptacle,
    )
    # opposing pushes from the two filtered bodies in env 0: net zero, magnitudes add
    push = torch.tensor([2.0, -1.0, 0.5])
    matrices["contact_receptacle_unwanted_0"][0, 0, 0] = push
    matrices["contact_receptacle_unwanted_0"][0, 0, 1] = -push
    expected, expected_sensors, _ = contact_fixture(
        robot=robot,
        bodies=bodies,
        matrices=matrices,
        **receptacle,
    )
    _, _, sensors, _, actual = program_contact_graph(
        contact_cfg(
            robot=robot,
            bodies=bodies,
            **receptacle,
            expected_receptacle_filter_count=len(RECEPTACLE_FILTERS),
        ),
        matrices,
    )
    _assert_same_sensors(sensors, expected_sensors)
    assert sensors["contact_receptacle_unwanted_0"].cfg.prim_path == TARGET_PATH
    _assert_equal_outputs(actual, expected)
    torch.testing.assert_close(
        actual["receptacle_unwanted_contact_scalar"][0], 2 * torch.norm(push), rtol=0, atol=1e-6
    )
    torch.testing.assert_close(
        actual["receptacle_unwanted_contact_force"][0], torch.zeros(3), rtol=0, atol=0
    )
    assert actual["receptacle_unwanted_contact_obs"].shape == (N, 1)


def test_source_node_refresh_tracks_new_readings_without_host_sync(recording_sensors) -> None:
    robot, bodies = RIGS["kuka_allegro"]
    _, _, matrices = contact_fixture(
        robot=robot, bodies=bodies, target_object_contact_path=TARGET_PATH
    )
    _, node, sensors, tick, before = program_contact_graph(
        contact_cfg(robot=robot, bodies=bodies, target_object_contact_path=TARGET_PATH), matrices
    )
    for sensor in sensors.values():
        sensor.data.force_matrix_w.mul_(3.0)
    with no_host_sync():
        tick.step()
    after = program_outputs(node)
    torch.testing.assert_close(
        after["fingertip_contact_forces"], 3.0 * before["fingertip_contact_forces"]
    )
    expected, *_ = contact_fixture(
        robot=robot,
        bodies=bodies,
        target_object_contact_path=TARGET_PATH,
        matrices={k: v * 3.0 for k, v in matrices.items()},
    )
    _assert_equal_outputs(after, expected)


@pytest.mark.parametrize("receptacle", [False, True])
def test_source_node_reset_zeros_the_channels_of_the_reset_envs_only(
    receptacle: bool, recording_sensors
) -> None:
    """The node zeros every published channel for the reset envs: the channels
    are its own state and a completed reset cancels its pending refresh, and
    the backend contact sensor's reset (PhysX and Newton alike) zeros its force
    buffers but marks the envs outdated, so a sensor read refills them from the
    solver's last report. Zeroing the node's buffers ensures the first
    post-reset read sees no contact at spawn, the untouched envs keep their
    values (re-read from the unchanged sensors; the sibling below moves them),
    and the next tick re-reads the sensors."""
    robot, bodies = RIGS["kuka_allegro"]
    program_extra: dict = dict(target_object_contact_path=TARGET_PATH)
    fixture_extra: dict = dict(program_extra)
    if receptacle:
        program_extra.update(
            compute_receptacle_unwanted_contact=True,
            receptacle_contact_filter_paths=RECEPTACLE_FILTERS,
            expected_receptacle_filter_count=len(RECEPTACLE_FILTERS),
        )
        fixture_extra.update(
            compute_receptacle_unwanted_contact=True,
            receptacle_contact_filter_paths=list(RECEPTACLE_FILTERS),
        )
    expected, _, matrices = contact_fixture(
        robot=robot, bodies=bodies, filters_m=len(RECEPTACLE_FILTERS), **fixture_extra
    )
    graph, node, _, tick, before = program_contact_graph(
        contact_cfg(robot=robot, bodies=bodies, **program_extra), matrices
    )
    reset_ids = torch.tensor([0, 2])
    kept_ids = torch.tensor([1, 3])
    assert (
        torch.count_nonzero(before["fingertip_contact_forces"][reset_ids]) > 0
    )  # the stale values to clear

    with no_host_sync():
        graph.reset(reset_ids)
    partial = program_outputs(node)
    for name, value in partial.items():
        assert torch.count_nonzero(value[reset_ids]) == 0, name
        torch.testing.assert_close(
            value[kept_ids], before[name][kept_ids], rtol=0, atol=0, msg=name
        )

    with no_host_sync():
        graph.reset()
    for name, value in program_outputs(node).items():
        assert torch.count_nonzero(value) == 0, name

    with no_host_sync():
        tick.step()
    _assert_equal_outputs(program_outputs(node), expected)


def test_source_node_reset_publishes_the_current_reading_for_the_untouched_envs(
    recording_sensors,
) -> None:
    """A tick arms this node's refresh and a completed reset cancels it for the
    whole node, so on a reset step where nothing pulled the channels between the
    tick and the partial reset the untouched envs would otherwise serve the
    previous cycle's forces: ``reset()`` publishes the current reading for every
    env before it zeros the reset rows (red at the zero-only reset: rows 1/3 stale)."""
    robot, bodies = RIGS["kuka_allegro"]
    _, _, matrices = contact_fixture(
        robot=robot,
        bodies=bodies,
        filters_m=len(RECEPTACLE_FILTERS),
        receptacle_contact_filter_paths=list(RECEPTACLE_FILTERS),
        target_object_contact_path=TARGET_PATH,
        compute_receptacle_unwanted_contact=True,
    )
    graph, node, sensors, tick, before = program_contact_graph(
        contact_cfg(
            robot=robot,
            bodies=bodies,
            receptacle_contact_filter_paths=RECEPTACLE_FILTERS,
            expected_receptacle_filter_count=len(RECEPTACLE_FILTERS),
            target_object_contact_path=TARGET_PATH,
            compute_receptacle_unwanted_contact=True,
        ),
        matrices,
    )
    scaled = {
        key: 3.0 * matrix for key, matrix in matrices.items()
    }  # the physics step moved every sensor
    expected, _, _ = contact_fixture(
        robot=robot,
        bodies=bodies,
        matrices=scaled,
        receptacle_contact_filter_paths=list(RECEPTACLE_FILTERS),
        target_object_contact_path=TARGET_PATH,
        compute_receptacle_unwanted_contact=True,
    )
    _load(sensors, scaled)
    reset_ids, kept_ids = torch.tensor([0, 2]), torch.tensor([1, 3])
    assert not torch.equal(
        expected["fingertip_contact_forces"][kept_ids], before["fingertip_contact_forces"][kept_ids]
    )

    with no_host_sync():
        tick.step()  # arms the refresh; nothing pulls the channels
        graph.reset(reset_ids)  # cancels it for the whole node
    after = program_outputs(node)
    for name, value in after.items():
        assert torch.count_nonzero(value[reset_ids]) == 0, name
        torch.testing.assert_close(
            value[kept_ids], expected[name][kept_ids], rtol=0, atol=0, msg=name
        )


def test_source_node_expected_filter_count_mismatch_is_refused_at_first_reset(
    recording_sensors,
) -> None:
    robot, bodies = RIGS["kuka_allegro"]
    _, _, matrices = contact_fixture(robot=robot, bodies=bodies)
    matrices["contact_index_0"] = torch.zeros(N, 1, 2, 3)  # two filtered bodies, one expected
    env = SimpleNamespace(
        num_envs=N,
        device="cpu",
        physics_backend=PhysicsBackend.PHYSX,
        scene=SimpleNamespace(sensors={}),
    )
    with build("contact", info=INFO) as graph:
        tick = Tick()
        node = contact_cfg(
            robot=robot, bodies=bodies, expected_manipulated_object_filter_count=1
        ).make(env, refresh_on=tick.tick)
    node.setup_scene()
    _load(env.scene.sensors, matrices)
    with pytest.raises(RuntimeError, match="finger:index:0.*expected 1.*found 2"):
        graph.reset()


@pytest.mark.parametrize(
    ("key", "label", "overrides"),
    [
        ("contact_index_0", "finger:index:0", {}),
        ("contact_target", "object-target", dict(target_object_contact_path=TARGET_PATH)),
    ],
)
def test_source_node_body_axis_above_one_is_refused_at_first_reset(
    key: str, label: str, overrides: dict, recording_sensors
) -> None:
    """A finger or target pattern that resolves to several rigid bodies per env would
    have their forces summed as one body's; the first reset refuses it (the
    receptacle sensors are the deliberate exception, pinned below)."""
    robot, bodies = RIGS["kuka_allegro"]
    _, _, matrices = contact_fixture(robot=robot, bodies=bodies, **overrides)
    matrices[key] = torch.zeros(N, 2, 1, 3)  # two bodies on the sensor's own axis, one expected
    env = SimpleNamespace(
        num_envs=N,
        device="cpu",
        physics_backend=PhysicsBackend.PHYSX,
        scene=SimpleNamespace(sensors={}),
    )
    with build("contact", info=INFO) as graph:
        tick = Tick()
        node = contact_cfg(robot=robot, bodies=bodies, **overrides).make(env, refresh_on=tick.tick)
    node.setup_scene()
    _load(env.scene.sensors, matrices)
    with pytest.raises(RuntimeError, match=f"{label}.*resolved to 2 bodies.*expected 1"):
        graph.reset()


def test_source_node_receptacle_sensor_may_resolve_several_bodies(recording_sensors) -> None:
    """The receptacle scalar sums magnitudes over every body its path resolves to,
    so its body axis is free: ``B = 2`` passes the first reset."""
    robot, bodies = RIGS["kuka_allegro"]
    receptacle = ContactOptions(
        target_object_contact_path=TARGET_PATH,
        compute_receptacle_unwanted_contact=True,
        receptacle_contact_filter_paths=list(RECEPTACLE_FILTERS),
    )
    _, _, matrices = contact_fixture(
        robot=robot, bodies=bodies, filters_m=len(RECEPTACLE_FILTERS), **receptacle
    )
    matrices["contact_receptacle_unwanted_0"] = torch.randn(
        N, 2, len(RECEPTACLE_FILTERS), 3, generator=torch.Generator().manual_seed(3)
    )
    expected, _, _ = contact_fixture(robot=robot, bodies=bodies, matrices=matrices, **receptacle)
    *_, actual = program_contact_graph(
        contact_cfg(
            robot=robot,
            bodies=bodies,
            **{**receptacle, "receptacle_contact_filter_paths": RECEPTACLE_FILTERS},
            expected_receptacle_filter_count=len(RECEPTACLE_FILTERS),
        ),
        matrices,
    )
    _assert_equal_outputs(actual, expected)
    matrix = matrices["contact_receptacle_unwanted_0"]
    torch.testing.assert_close(
        actual["receptacle_unwanted_contact_scalar"],
        torch.norm(matrix, dim=-1).sum(dim=(1, 2)),
        rtol=0,
        atol=1e-6,
    )


def test_source_node_force_matrix_with_the_wrong_batch_is_refused(recording_sensors) -> None:
    robot, bodies = RIGS["kuka_allegro"]
    _, _, matrices = contact_fixture(robot=robot, bodies=bodies)
    matrices["contact_middle_0"] = torch.ones(1, 1, 1, 3)
    env = SimpleNamespace(
        num_envs=N,
        device="cpu",
        physics_backend=PhysicsBackend.PHYSX,
        scene=SimpleNamespace(sensors={}),
    )
    with build("contact", info=INFO) as graph:
        tick = Tick()
        node = contact_cfg(robot=robot, bodies=bodies).make(env, refresh_on=tick.tick)
    node.setup_scene()
    _load(env.scene.sensors, matrices)
    # the first reset reads every filtered matrix for the shape invariants
    with pytest.raises(RuntimeError, match=r"finger:middle:0.*\(1, 1, 1, 3\).*4 envs"):
        graph.reset()


def test_source_node_single_entry_target_paths_is_the_single_target(recording_sensors) -> None:
    _, _, matrices = contact_fixture(
        robot="Robot", bodies=KA_BODIES, target_object_contact_path=TARGET_PATH
    )
    _, _, sensors, _, actual = program_contact_graph(
        contact_cfg(robot="Robot", bodies=KA_BODIES, target_object_contact_paths=(TARGET_PATH,)),
        matrices,
    )
    assert sensors["contact_target"].cfg.prim_path == TARGET_PATH
    assert actual["object_target_contact_scalar"].shape == (N,)


def test_source_node_receptacle_filter_count_mismatch_is_refused_at_first_reset(
    recording_sensors,
) -> None:
    robot, bodies = RIGS["kuka_allegro"]
    receptacle = ContactOptions(
        target_object_contact_path=TARGET_PATH,
        compute_receptacle_unwanted_contact=True,
        receptacle_contact_filter_paths=RECEPTACLE_FILTERS,
    )
    _, _, matrices = contact_fixture(
        robot=robot, bodies=bodies, filters_m=len(RECEPTACLE_FILTERS), **receptacle
    )
    matrices["contact_receptacle_unwanted_0"] = torch.zeros(
        N, 1, 3, 3
    )  # three filtered bodies, two expected
    env = SimpleNamespace(
        num_envs=N,
        device="cpu",
        physics_backend=PhysicsBackend.PHYSX,
        scene=SimpleNamespace(sensors={}),
    )
    with build("contact", info=INFO) as graph:
        tick = Tick()
        node = contact_cfg(
            robot=robot,
            bodies=bodies,
            **receptacle,
            expected_receptacle_filter_count=len(RECEPTACLE_FILTERS),
        ).make(env, refresh_on=tick.tick)
    node.setup_scene()
    _load(env.scene.sensors, matrices)
    with pytest.raises(RuntimeError, match="receptacle:0.*expected 2.*found 3"):
        graph.reset()


def test_source_node_requires_the_env() -> None:
    with pytest.raises(GraphError, match="requires env"):
        with build("deployable", info=INFO):
            contact_cfg(robot="Robot", bodies=KA_BODIES).make(refresh_on=external("tick"))


@pytest.mark.parametrize(
    "pattern, expected",
    [
        ("index_link_3", ["index_link_3"]),
        ("right_index_(DP|elastomer)", ["right_index_DP", "right_index_elastomer"]),
        ("a_(x|y)_b_(1|2)", ["a_x_b_1", "a_x_b_2", "a_y_b_1", "a_y_b_2"]),
    ],
)
def test_source_helper_expand_body_pattern_keeps_order(pattern: str, expected: list[str]) -> None:
    """Plain and chained alternations keep their ordering."""
    assert expand_body_pattern(pattern) == expected


def _robot_usd(tmp_path: Path, *, default_prim: bool, rigid_bodies: tuple[str, ...]) -> str:
    from pxr import Usd, UsdGeom, UsdPhysics

    usd_path = str(tmp_path / "robot.usda")
    stage = Usd.Stage.CreateNew(usd_path)
    root = UsdGeom.Xform.Define(stage, "/RobotAsset").GetPrim()
    if default_prim:
        stage.SetDefaultPrim(root)
    for body in rigid_bodies:
        UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Xform.Define(stage, body).GetPrim())
    stage.GetRootLayer().Save()
    return usd_path


def test_usd_filter_paths_keep_nested_bodies_under_the_target_prim(tmp_path: Path) -> None:
    usd = _robot_usd(tmp_path, default_prim=True, rigid_bodies=("/RobotAsset/links/tool",))
    assert resolve_rigid_body_filter_paths_from_usd(usd, "/World/envs/env_.*/Robot") == [
        "/World/envs/env_.*/Robot/links/tool"
    ]


def test_usd_filter_paths_include_rigid_bodies_inside_instances(tmp_path: Path) -> None:
    from pxr import Usd, UsdGeom, UsdPhysics

    part_path = str(tmp_path / "part.usda")
    part = Usd.Stage.CreateNew(part_path)
    part.SetDefaultPrim(UsdGeom.Xform.Define(part, "/Part").GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Xform.Define(part, "/Part/tool").GetPrim())
    part.GetRootLayer().Save()

    usd = _robot_usd(tmp_path, default_prim=True, rigid_bodies=("/RobotAsset/base",))
    stage = Usd.Stage.Open(usd)
    for name in ("left", "right"):
        instance = UsdGeom.Xform.Define(stage, f"/RobotAsset/{name}").GetPrim()
        instance.GetReferences().AddReference(part_path)
        instance.SetInstanceable(True)
        assert instance.IsInstance()
        assert stage.GetPrimAtPath(f"/RobotAsset/{name}/tool").IsInstanceProxy()
    stage.GetRootLayer().Save()

    assert resolve_rigid_body_filter_paths_from_usd(usd, "/World/envs/env_.*/Robot") == [
        "/World/envs/env_.*/Robot/base",
        "/World/envs/env_.*/Robot/left/tool",
        "/World/envs/env_.*/Robot/right/tool",
    ]


def test_usd_filter_paths_refuse_an_asset_without_rigid_bodies(tmp_path: Path) -> None:
    usd = _robot_usd(tmp_path, default_prim=True, rigid_bodies=())
    with pytest.raises(ValueError, match="no rigid bodies found"):
        resolve_rigid_body_filter_paths_from_usd(usd, "/World/envs/env_.*/Robot")


def test_usd_filter_paths_refuse_an_asset_without_a_default_prim(tmp_path: Path) -> None:
    usd = _robot_usd(tmp_path, default_prim=False, rigid_bodies=("/RobotAsset",))
    with pytest.raises(ValueError, match="no valid default prim"):
        resolve_rigid_body_filter_paths_from_usd(usd, "/World/envs/env_.*/Robot")


def test_usd_filter_paths_refuse_an_unreadable_asset(tmp_path: Path) -> None:
    from pxr import Tf

    with pytest.raises(Tf.ErrorException, match="Failed to open layer"):
        resolve_rigid_body_filter_paths_from_usd(
            str(tmp_path / "missing.usda"), "/World/envs/env_.*/Robot"
        )


def test_source_fixture_contact_path_is_the_regex_the_fixture_binds() -> None:
    """One source for the fixture's prim regex: the sensor path equals
    ``fixture_nodes.board_prim_regex`` and ``FixtureSourceNode.setup_scene`` binds its board through that
    helper, spelling no regex of its own. The bind itself needs Kit, so the
    pin reads its source."""
    assert fixture_contact_path("board", "board") == "/World/envs/env_.*/board/board"
    assert fixture_contact_path("fixture", "plate") == board_prim_regex("fixture", "plate")
    bind = inspect.getsource(FixtureSourceNode.setup_scene)
    assert "board_prim_regex(cfg.entity_name, cfg.board_prim_name)" in bind
    assert "env_.*" not in bind


# --- the RS rig on a live scene (GPU) ----------------------------------------

_ROOT = Path(__file__).resolve().parents[2]
_PROBE_OK = "RS_CONTACT_RIG_PROBE_OK"
_REQUIRE_GPU = "DEXTRAH_REQUIRE_GPU_TESTS"
_PROBE_BOOTSTRAP = (
    "from isaaclab.app import AppLauncher; app = AppLauncher(headless=True, device='cuda:0').app; "
    "from tests.program.test_contact_nodes import rs_contact_rig_probe; rs_contact_rig_probe(app)"
)


def _skip_or_fail(reason: str) -> None:
    if os.environ.get(_REQUIRE_GPU) == "1":
        pytest.fail(reason)
    pytest.skip(reason)


@pytest.mark.gpu
def test_source_node_rs_rig_binds_and_reads_forces_on_a_live_scene_gpu() -> None:
    """The RS cell's rig through ``ContactSensorSourceNode`` on a Kit scene: the
    ``(DP|elastomer)`` alternations resolve to one body per env each, every output is
    finite with its shape through one episode, a rig body reads a nonzero force once a
    cuboid lands on the palm. Runs in a child process (Kit owns the process)."""
    if importlib.util.find_spec("isaaclab.app") is None:
        _skip_or_fail("Isaac Lab runtime is unavailable")
    if not torch.cuda.is_available():
        _skip_or_fail("CUDA is unavailable")
    result = subprocess.run(
        [sys.executable, "-c", _PROBE_BOOTSTRAP],
        cwd=_ROOT,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=600,
        check=False,
    )
    report = "\n".join(
        line for line in result.stdout.splitlines() if line.startswith("[") and "]" in line[:7]
    )
    print(report, flush=True)
    assert result.returncode == 0, result.stdout[-4000:]
    assert _PROBE_OK in result.stdout, "the probe child exited before its verdict"


def rs_contact_rig_probe(app, num_envs: int = 4, steps: int = 90) -> None:
    """Child body of the live-scene test (Kit already launched by the caller)."""
    import isaaclab.sim as sim_utils
    from isaaclab.assets import (
        Articulation,
        ArticulationCfg,
        RigidObject,
        RigidObjectCfg,
    )
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg

    from dextrah.assets.tree_paths import local_path
    from dextrah.nodes.scene.cloning import (
        clone_environments,
        filter_scene_collisions,
        prepare_scene_clone_roots,
        resolve_clone_paths,
    )
    from dextrah.physics.reads import isaaclab_array_to_torch
    from tests.conftest import bind_library_trees

    device = "cuda:0"
    dt = 1.0 / 120.0
    cube = 0.06
    cell = RIZON_SHARPA_CELL
    rig = active_hand(cell.profile_cfg).contacts
    # The trees the parent test binds: a child process inherits no binding.
    bind_library_trees({}, "tests/program/test_contact_nodes.py live-scene probe")
    checks: list[tuple[str, bool, str]] = []

    def expect(label: str, ok: bool, detail: str = "") -> None:
        checks.append((label, ok, detail))
        print(f"[{'ok' if ok else 'FAIL'}] {label}" + (f": {detail}" if detail else ""), flush=True)

    try:
        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=dt, device=device))
        # As the released PhysX tasks: a replicated PhysX scene parses only the clone sources,
        # so the per-env cuboids authored after cloning would get no rigid body.
        scene = InteractiveScene(
            InteractiveSceneCfg(num_envs=num_envs, env_spacing=2.5, replicate_physics=False)
        )
        env = SimpleNamespace(
            num_envs=num_envs,
            device=device,
            sim=sim,
            scene=scene,
            physics_backend=PhysicsBackend.PHYSX,
        )
        prepare_scene_clone_roots(scene, num_envs)

        # the articulation prototype at env_0 with its clone group (ArticulationSourceNode's
        # shape); contact sensors are activated on the spawn
        pcfg = cell.profile_cfg
        robot_cfg: ArticulationCfg = cell.robot_cfg.replace(
            prim_path=f"/World/envs/env_.*/{ROBOT}",
            spawn=cell.robot_cfg.spawn.replace(
                usd_path=local_path(cell.robot_cfg.spawn.usd_path), activate_contact_sensors=True
            ),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=pcfg.robot_base_pos,
                rot=pcfg.robot_base_rot,
                joint_pos=dict(zip(pcfg.joint_names, pcfg.home_position, strict=True)),
            ),
        )
        spawn_path, destination = resolve_clone_paths(
            robot_cfg.prim_path, scene.cloner_cfg.clone_template
        )
        robot_cfg.spawn.spawn_path = spawn_path
        robot = Articulation(robot_cfg)
        scene.articulations["robot"] = robot
        robot_spawn = SimpleNamespace(clone_groups=lambda: [([spawn_path], destination)])

        with build("rs_contact_rig", info=Info(num_envs, device)) as graph:
            tick = Tick()
            contacts = ContactSensorSourceNodeCfg(
                finger_bodies=dict(rig.bodies),
                robot_prim_name=ROBOT,
                manipulated_object_contact_path=OBJECT_PATH,
                contact_force_threshold=THRESHOLD,
                expected_manipulated_object_filter_count=1,
            ).make(env, refresh_on=tick.tick)
        contacts.setup_scene()  # sensors bind before cloning
        clone_environments(scene, [robot_spawn], num_envs)
        # one dynamic cuboid per env under the reposing object path (post-clone); an asset
        # does not author its prim, so each cuboid is spawned directly
        cube_cfg = sim_utils.CuboidCfg(
            size=(cube, cube, cube),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.2),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            activate_contact_sensors=True,
        )
        for i in range(num_envs):
            sim_utils.create_prim(f"/World/envs/env_{i}/object", "Xform")
            cube_cfg.func(
                f"/World/envs/env_{i}/object/reposing_obj", cube_cfg, translation=(0.3, 0.0, 1.0)
            )
        cubes = RigidObject(RigidObjectCfg(prim_path=OBJECT_PATH, spawn=None))
        scene.rigid_objects["object"] = cubes
        filter_scene_collisions(scene, [robot_spawn])
        sim.reset()
        scene.update(dt)
        graph.reset()

        keys = sorted(scene.sensors)
        expected_keys = sorted(
            f"contact_{finger}_{idx}"
            for finger, body in rig.bodies.items()
            for idx in range(len(expand_body_pattern(body)))
        )
        expect("sensor keys: one per expanded body", keys == expected_keys, str(keys))
        for key in keys:
            shape = tuple(isaaclab_array_to_torch(scene.sensors[key].data.force_matrix_w).shape)
            expect(f"{key} resolved to one body per env", shape == (num_envs, 1, 1, 3), str(shape))

        # the cuboid starts just above the palm body, at rest, and falls onto it
        palm = robot.body_names.index(active_hand(cell.profile_cfg).palm_body)
        palm_pos = isaaclab_array_to_torch(robot.data.body_pos_w)[:, palm]
        pose = torch.zeros(num_envs, 7, device=device)
        pose[:, :3] = palm_pos + torch.tensor([0.0, 0.0, 0.03 + cube / 2], device=device)
        pose[:, 6] = 1.0  # identity; Isaac Lab 3.0 root pose is XYZW (x, y, z, w)
        env_ids = torch.arange(num_envs, device=device)
        cubes.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
        cubes.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros(num_envs, 6, device=device), env_ids=env_ids
        )

        names = _output_names(contacts.cfg)
        shapes = {
            "fingertip_contact_forces": (num_envs, len(rig.bodies)),
            "num_fingers_in_contact": (num_envs,),
            "num_fingers_in_contact_obs": (num_envs, 1),
            "object_target_contact_force": (num_envs, 3),
            "object_target_contact_scalar": (num_envs,),
            **{f"contact_force_{f}": (num_envs, 3) for f in rig.bodies},
        }
        peak = torch.zeros(num_envs, len(rig.bodies), device=device)
        max_count = torch.zeros(num_envs, device=device)
        finite = shapes_ok = True
        for _ in range(steps):
            sim.step(render=False)
            scene.update(dt)
            tick.step()
            values = {name: getattr(contacts, name) for name in names}
            finite = finite and all(bool(torch.isfinite(v).all()) for v in values.values())
            shapes_ok = shapes_ok and all(tuple(values[n].shape) == shapes[n] for n in names)
            peak = torch.maximum(peak, values["fingertip_contact_forces"])
            max_count = torch.maximum(max_count, values["num_fingers_in_contact"])
        expect("every output finite at every step", finite)
        expect("every output keeps its shape at every step", shapes_ok)
        expect(
            "a rig body read a nonzero force in every env once the cuboid landed",
            bool((peak.max(dim=-1).values > 0).all()),
            "peak |F| per body "
            + str({f: round(v, 3) for f, v in zip(rig.bodies, peak[0].tolist(), strict=True)}),
        )
        expect(
            "the in-contact count stays within the rig size",
            bool((max_count <= len(rig.bodies)).all()),
            str(max_count.tolist()),
        )
        expect(
            "no target path: zero target outputs",
            bool((contacts.object_target_contact_scalar == 0).all()),
        )
        failed = [label for label, ok, _ in checks if not ok]
        if failed:
            raise AssertionError(f"{len(failed)} check(s) failed: {failed}")
        print(_PROBE_OK, flush=True)
    except BaseException:
        traceback.print_exc()
        os._exit(1)
    app.close()


# --- observations and penalties --------------------------------------------


@pytest.mark.parametrize("cell", [KUKA_ALLEGRO_CELL, RIZON_SHARPA_CELL], ids=["ka", "rs"])
def test_contact_obs_uses_cell_order(cell: RobotCellCfg) -> None:
    order = active_hand(cell.profile_cfg).contacts.order
    # Reverse keyword insertion order so only the configured order can pass.
    values = {
        finger: torch.arange(N * 3, dtype=torch.float32).reshape(N, 3) + 100 * i
        for i, finger in enumerate(reversed(order))
    }
    expected = torch.cat([values[finger] for finger in order], dim=1)
    with build("contact_obs", info=INFO):
        refs = {finger: external(finger, shape=value.shape) for finger, value in values.items()}
        node = ContactForcesObsNodeCfg(finger_order=order).make(**refs)
    for finger, value in values.items():
        refs[finger].set(value)
    with no_host_sync():
        actual = node.contact_forces_obs.clone()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.shape == (N, len(order) * 3)
    # A later input write must invalidate the packed observation.
    refs[order[0]].set(values[order[0]] * 2)
    with no_host_sync():
        updated = node.contact_forces_obs.clone()
    torch.testing.assert_close(updated[:, :3], values[order[0]] * 2, rtol=0, atol=0)
    torch.testing.assert_close(updated[:, 3:], expected[:, 3:], rtol=0, atol=0)


@pytest.mark.parametrize("shaped", [False, True, pytest.param(None, id="omitted")])
def test_contact_penalty_shaping_and_reward_subtraction(shaped: bool | None) -> None:
    # Inside, exactly on, and outside the XY boundary; Z must not affect centering.
    positions = torch.tensor([[0.0, 0.0, 9.0], [0.5, 0.0, 0.0], [0.6, 0.0, 0.0], [0.3, 0.3, 0.0]])
    goals = torch.zeros(N, 3)
    contact = torch.tensor([0.0, 2.0, 8.0, 4.0])
    params = dict(scale=0.2, rich_region_size=0.5, reduction_scalar=0.1)
    if shaped is not None:
        params["use_shaped"] = shaped
    if shaped is False:
        expected = torch.tensor([0.0, 2.0, 8.0, 4.0]) * 0.2
    else:
        expected = torch.tensor([0.0, 2.0, 8.0, 0.4]) * 0.2
    with build("contact_penalty", info=INFO):
        force = external("contact", shape=(N,))
        pos = external("pos", shape=(N, 3))
        goal = external("goal", shape=(N, 3))
        reward = external("reward", shape=(N,))
        node = ContactPenaltyNodeCfg(**params).make(
            contact_force=force, object_pos=pos, goal_pos=goal
        )
        total = RewardAggregatorNodeCfg().make(terms=[reward], penalties=[node.penalty])
    force.set(contact)
    pos.set(positions)
    goal.set(goals)
    reward.set(torch.full((N,), 10.0))
    with no_host_sync():
        actual = node.penalty.clone()
        actual_total = total.total_reward.clone()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_total, 10.0 - expected, rtol=0, atol=0)
    assert actual[1] > 0


@pytest.mark.parametrize("kind", ["vector", "magnitude"])
@pytest.mark.parametrize("aggregation", ["max", "sum", "mean"])
@pytest.mark.parametrize("level", [0, 20, 35, 50, 70])
@pytest.mark.parametrize("cap", [None, 3.0, 4.0])
def test_force_penalty_all_outputs(
    kind: str, aggregation: str, level: int, cap: float | None
) -> None:
    vectors = [
        torch.tensor([[0.0, 0.0, 0.0], [0.6, 0.8, 0.0], [3.0, 4.0, 0.0], [-6.0, -8.0, 0.0]]),
        torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.5], [-4.0, 0.0, 0.0], [0.0, 0.0, 2.0]]),
    ]
    values = (
        vectors if kind == "vector" else [-torch.linalg.vector_norm(f, dim=-1) for f in vectors]
    )
    params = dict(
        force_input_kind=kind,
        aggregation=aggregation,
        force_threshold=1.0,
        final_scale=0.25,
        adr_start=20.0,
        adr_end=50.0,
        max_penalty=cap,
    )
    # Magnitudes are (0, 1, 5, 10) and (0, .5, 4, 2); excess costs
    # above 1 N are therefore (0, 0, 16, 81) and (0, 0, 9, 1).
    raw = torch.tensor(
        {
            "max": [0.0, 0.0, 16.0, 81.0],
            "sum": [0.0, 0.0, 25.0, 82.0],
            "mean": [0.0, 0.0, 12.5, 41.0],
        }[aggregation]
    )
    scale = {0: 0.0, 20: 0.0, 35: 0.125, 50: 0.25, 70: 0.25}[level]
    uncapped = raw * scale
    penalty = uncapped if cap is None else torch.minimum(uncapped, torch.full((N,), cap))
    active = torch.zeros(N) if cap is None else (uncapped > cap).float()
    expected = dict(
        penalty=penalty,
        raw=raw,
        effective_scale=torch.full((N,), scale),
        uncapped=uncapped,
        cap_active=active,
    )
    names = tuple(expected)
    with build("force_penalty", info=INFO):
        refs = [external(f"f{i}", shape=value.shape) for i, value in enumerate(values)]
        adr = external("adr", shape=(), dtype=torch.int64)
        node = ContactForcePenaltyNodeCfg(**params).make(adr_level=adr, forces=refs)
    for ref, value in zip(refs, values, strict=True):
        ref.set(value)
    adr.set(torch.tensor(level))
    with no_host_sync():
        actual = []
        # OutTensor assignments copy views into owned output buffers.
        for name in ("penalty", "raw", "effective_scale", "uncapped", "cap_active"):
            output = getattr(node, name)
            assert output.is_contiguous(), name
            actual.append(output.clone())
    for value, name in zip(actual, names, strict=True):
        torch.testing.assert_close(value, expected[name], rtol=0, atol=0, msg=name)
        assert value.shape == (N,)


@pytest.mark.parametrize("width", [1, 5])
def test_contact_binary_strict_threshold(width: int) -> None:
    values = torch.tensor([[-0.1, 0.0, 0.1, 0.11, 1.0]]).repeat(N, 1)
    if width == 1:
        values = torch.tensor([-0.1, 0.1, 0.11, 1.0])
    if width == 1:
        expected = torch.tensor([[0.0], [0.0], [1.0], [1.0]])
    else:
        expected = torch.tensor([[0.0, 0.0, 0.0, 1.0, 1.0]]).repeat(N, 1)
    with build("binary", info=INFO):
        forces = external("forces", shape=values.shape)
        node = ContactBinaryNodeCfg(threshold=0.1).make(forces=forces)
    forces.set(values)
    with no_host_sync():
        actual = node.contact_binary.clone()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.shape == (N, width)


def test_fingertip_pos_contact_interleaves_positions_and_selected_contacts() -> None:
    positions = torch.arange(N * 12, dtype=torch.float32).reshape(N, 12) / 10
    contacts = torch.tensor([[0.0, 1.0, 1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0, 0.0]]).repeat(2, 1)
    with build("fingertip_contact", info=INFO):
        pos = external("pos", shape=positions.shape)
        contact = external("contact", shape=contacts.shape)
        node = FingertipPosContactFlatNodeCfg(num_fingertips=4, contact_indices=(0, 1, 3, 4)).make(
            fingertip_pos=pos, contact=contact
        )
    pos.set(positions)
    contact.set(contacts)
    with no_host_sync():
        actual = node.fingertip_pos_contact_flat.clone()
    assert actual.shape == (N, 16)
    torch.testing.assert_close(actual[:, 0::4], positions[:, 0::3], rtol=0, atol=0)
    torch.testing.assert_close(actual[:, 1::4], positions[:, 1::3], rtol=0, atol=0)
    torch.testing.assert_close(actual[:, 2::4], positions[:, 2::3], rtol=0, atol=0)
    torch.testing.assert_close(actual[:, 3::4], contacts[:, [0, 1, 3, 4]], rtol=0, atol=0)


@pytest.mark.parametrize("num_fingertips", [4, 5])
def test_hand_aux_splits_palm_first_fk_into_contiguous_outputs(num_fingertips: int) -> None:
    values = torch.arange(N * 21, dtype=torch.float32).reshape(N, 21) / 10
    with build("hand_aux", info=INFO):
        fk = external("fk", shape=values.shape)
        node = HandAuxNodeCfg(num_fingertips=num_fingertips).make(fk_pos=fk)
    fk.set(values)
    with no_host_sync():
        # OutTensor owns these buffers even though compute assigns FK slices.
        palm_output, tips_output = node.palm_pos, node.fingertip_pos_flat
        assert palm_output.is_contiguous()
        assert tips_output.is_contiguous()
        palm, tips = palm_output.clone(), tips_output.clone()
    torch.testing.assert_close(palm, values[:, :3], rtol=0, atol=0)
    torch.testing.assert_close(tips, values[:, 3 : 3 + 3 * num_fingertips], rtol=0, atol=0)


def test_contact_obs_rejects_wiring_that_misses_its_order() -> None:
    with pytest.raises(ValueError, match="finger_order wiring mismatch"):
        with build("bad_obs", info=INFO):
            ContactForcesObsNodeCfg(finger_order=("thumb",)).make(index=external("index"))


def test_force_penalty_rejects_duplicate_force_refs() -> None:
    with pytest.raises(ValueError, match="unique"):
        with build("duplicate_forces", info=INFO):
            f = external("f")
            ContactForcePenaltyNodeCfg(
                force_input_kind="vector",
                aggregation="sum",
                force_threshold=0.0,
                final_scale=0.1,
                adr_start=20.0,
                adr_end=50.0,
            ).make(adr_level=external("adr"), forces=[f, f])


@pytest.mark.parametrize(
    "cfg,inputs,output,match",
    [
        (
            ContactForcesObsNodeCfg(finger_order=("index",)),
            {"index": (1, 3)},
            "contact_forces_obs",
            "contact force",
        ),
        (
            ContactPenaltyNodeCfg(scale=0.1, use_shaped=False),
            {"contact_force": (N, 1), "object_pos": (N, 3), "goal_pos": (N, 3)},
            "penalty",
            "contact_force",
        ),
        (
            ContactPenaltyNodeCfg(scale=0.1, use_shaped=False),
            {"contact_force": (N,), "object_pos": (N, 3), "goal_pos": (1, 3)},
            "penalty",
            "goal_pos",
        ),
        (ContactBinaryNodeCfg(threshold=0.1), {"forces": (N, 1, 1)}, "contact_binary", "forces"),
        (
            FingertipPosContactFlatNodeCfg(num_fingertips=4, contact_indices=(0, 1, 3, 4)),
            {"fingertip_pos": (1, N * 12), "contact": (N, 5)},
            "fingertip_pos_contact_flat",
            "fingertip_pos",
        ),
        (
            FingertipPosContactFlatNodeCfg(num_fingertips=4, contact_indices=(0, 1, 3, 4)),
            {"fingertip_pos": (N, 12), "contact": (1, 5)},
            "fingertip_pos_contact_flat",
            "contact",
        ),
        (
            FingertipPosContactFlatNodeCfg(num_fingertips=4, contact_indices=(0, 1, 3, 4)),
            {"fingertip_pos": (N, 12), "contact": (N, 4)},
            "fingertip_pos_contact_flat",
            "contact_indices",
        ),
        (HandAuxNodeCfg(num_fingertips=4), {"fk_pos": (N, 12)}, "palm_pos", "fk_pos"),
    ],
)
def test_contact_compute_rejects_misshaped_inputs(
    cfg: NodeCfg, inputs: dict[str, tuple[int, ...]], output: str, match: str
) -> None:
    with build("bad_shapes", info=INFO):
        refs = {name: external(name, shape=shape) for name, shape in inputs.items()}
        node = cfg.make(**refs)
    for name, shape in inputs.items():
        refs[name].set(torch.zeros(shape))
    with pytest.raises(ValueError, match=match):
        getattr(node, output)


@pytest.mark.parametrize(
    "kind,force_shape,adr_shape,match",
    [
        ("vector", (N,), (), "forces"),
        ("magnitude", (N, 1), (), "forces"),
        ("vector", (N, 3), (1,), "adr_level"),
    ],
)
def test_force_penalty_rejects_misshaped_inputs(
    kind: str, force_shape: tuple[int, ...], adr_shape: tuple[int, ...], match: str
) -> None:
    with build("force_shapes", info=INFO):
        force = external("force", shape=force_shape)
        adr = external("adr", shape=adr_shape)
        node = ContactForcePenaltyNodeCfg(
            force_input_kind=kind,
            aggregation="max",
            force_threshold=0.0,
            final_scale=0.1,
            adr_start=20.0,
            adr_end=50.0,
        ).make(adr_level=adr, forces=[force])
    force.set(torch.zeros(force_shape))
    adr.set(torch.zeros(adr_shape))
    with pytest.raises(ValueError, match=match):
        node.penalty


def test_unshaped_contact_penalty_needs_no_region_config() -> None:
    with build("unshaped", info=INFO):
        force = external("force", shape=(N,))
        pos = external("pos", shape=(N, 3))
        node = ContactPenaltyNodeCfg(scale=0.5, use_shaped=False).make(
            contact_force=force, object_pos=pos, goal_pos=pos
        )
    force.set(torch.arange(N, dtype=torch.float32))
    pos.set(torch.zeros(N, 3))
    torch.testing.assert_close(
        node.penalty, torch.arange(N, dtype=torch.float32) / 2, rtol=0, atol=0
    )
