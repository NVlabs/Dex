"""Rendered cameras require eager Fabric independently of their collision geometry."""

import pytest

from dextrah.nodes import camera_rig
from dextrah.nodes.fabric import FabricNode
from dextrah.nodes.scene.camera import camera_collision_specs
from dextrah.robots.cell import RobotCellCfg
from tests.program.conftest import CASES, TaskCase, fake_env_for

CAMERA_CASES = [case for case in CASES if case.cfg_factory().cameras]
# The tasks that render through a camera of their own, not a ``cfg.cameras`` stream.
FOVEATED_IDS = {
    "Dextrah-RizonSharpa-FoveatedClutterLift-Program",
    "Dextrah-RizonSharpa-TactileFoveatedClutterLift-Program",
}


@pytest.mark.parametrize("case", CAMERA_CASES, ids=[case.id for case in CAMERA_CASES])
def test_fabric_and_sensing_share_one_camera_resolution(
    case: TaskCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = case.cfg_factory()
    lookup = camera_rig.robot_cell
    resolved = False

    def cell_once(profile_name: str) -> RobotCellCfg:
        nonlocal resolved
        if resolved:
            raise AssertionError("camera calibration resolved twice in one program build")
        resolved = True
        return lookup(profile_name)

    monkeypatch.setattr(camera_rig, "robot_cell", cell_once)
    program = cfg.build_program(fake_env_for(cfg))
    fabrics = [node for node in program.graph.nodes.values() if isinstance(node, FabricNode)]
    assert fabrics
    expected = {f"camera_{name}" for name, stream in cfg.cameras.items() if stream.fabric_obstacle}
    expected |= {f"camera_mount_{mount}" for mount in cfg.fabric_camera_mounts}
    for node in fabrics:
        assert set(node.cfg.camera_collisions) == expected


@pytest.mark.parametrize("case", CASES, ids=[case.id for case in CASES])
def test_registered_fabric_execution_matches_rendering(case: TaskCase) -> None:
    cfg = case.cfg_factory()
    program = cfg.build_program(fake_env_for(cfg))
    fabrics = [node for node in program.graph.nodes.values() if isinstance(node, FabricNode)]
    assert fabrics
    renders = bool(cfg.cameras) or case.id in FOVEATED_IDS
    assert all(node.cfg.eager is renders for node in fabrics)


@pytest.mark.parametrize("case", CAMERA_CASES, ids=[case.id for case in CAMERA_CASES])
def test_excluding_every_camera_obstacle_keeps_fabric_eager(case: TaskCase) -> None:
    cfg = case.cfg_factory()
    for stream in cfg.cameras.values():
        stream.fabric_obstacle = False
    cfg.fabric_camera_mounts = ()
    program = cfg.build_program(fake_env_for(cfg))
    fabrics = [node for node in program.graph.nodes.values() if isinstance(node, FabricNode)]
    assert fabrics
    for node in fabrics:
        assert node.cfg.eager is True
        assert node.cfg.camera_collisions == {}


@pytest.mark.parametrize(
    "task_id",
    ["Dextrah-RizonSharpa-Cspace-FMB-Program", "Dextrah-RizonSharpa-Cspace-Reposing-Program"],
)
def test_a_camera_free_teacher_builds_its_named_mount_and_keeps_fabric_captured(
    task_id: str,
) -> None:
    """Every family resolves its rig with the cfg's mounts, so a camera-free teacher's named
    mount is a Fabric box while the fabric, rendering nothing, stays captured."""
    cfg = next(case for case in CASES if case.id == task_id).cfg_factory()
    assert not cfg.cameras
    cfg.fabric_camera_mounts = ("left",)
    program = cfg.build_program(fake_env_for(cfg))
    fabrics = [node for node in program.graph.nodes.values() if isinstance(node, FabricNode)]
    assert fabrics
    for node in fabrics:
        assert node.cfg.eager is False
        assert set(node.cfg.camera_collisions) == {"camera_mount_left"}


def test_a_stream_whose_collision_object_reads_as_a_mount_is_refused() -> None:
    """Stream ``mount_x``'s box would be ``camera_mount_x``, which the Isaac-free observer
    takes for an unrendered mount and draws without a frustum."""
    pose = (0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0)
    with pytest.raises(ValueError, match="'camera_mount_x' reads as a camera mount"):
        camera_collision_specs({"mount_x": pose}, {})
