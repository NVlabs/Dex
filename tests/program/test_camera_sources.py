"""Every program camera is its own ``CameraSourceNode`` with one declared parent
(``DESIGN.md``, camera parent contract).

Kit-free: the rigs build on the Rizon-Sharpa cell (the only cell with all three cameras) in a
headless graph, the refusals fire at construction, and a stereo reset composes the left eye
on the robot base pose and the right eye on this reset's left-eye pose in the env-local frame.
"""

from __future__ import annotations

from dataclasses import fields
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from dex_tensors.engine import Graph, GraphError, Tick, build, external
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation as R

from dextrah.compat.isaaclab_cfg import ArticulationCfg
from dextrah.envs.renderer_cfg import DextrahRendererCfg
from dextrah.envs.rizon_sharpa.common import RS_LEFT_CAMERA, RS_RIGHT_ON_LEFT_CAMERA
from dextrah.envs.rizon_sharpa.lift.program_env_cfg import RS_WRIST_CAMERA
from dextrah.fabric.world import CameraCollisionSpecs
from dextrah.geometry.transforms import base_to_env_pose_xyzw, transform_from_pose_xyzw
from dextrah.nodes import camera_rig
from dextrah.nodes.camera_rig import (
    CameraStreamCfg,
    CameraStreamParentCfg,
    DepthCameraMaskCfg,
    NoCameraMaskCfg,
    RobotBaseCameraParentCfg,
    resolve_camera_rig,
)
from dextrah.nodes.scene.articulation import (
    ArticulationSourceNode,
    ArticulationSourceNodeCfg,
)
from dextrah.nodes.scene.camera import (
    CameraSourceNode,
    CameraSourceNodeCfg,
    camera_transform_name,
    jittered_mount_poses,
)
from dextrah.physics.backend import PhysicsBackend
from dextrah.program.bases import Info
from dextrah.program.contract import camera_node
from dextrah.robots.base import RobotProfileCfg
from dextrah.robots.cell import FixedCameraCfg
from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL
from dextrah.sensors.camera import PinholeLens
from dextrah.sensors.camera_params import fixed_camera_params
from dextrah.tasks.vision import Vision

PROFILE = RIZON_SHARPA_CELL.profile_cfg.name


def test_camera_stream_refuses_implicit_parent() -> None:
    with pytest.raises((TypeError, ValueError), match="parent"):
        RS_LEFT_CAMERA.replace(parent=None)


def test_camera_stream_refuses_implicit_mask() -> None:
    values = {
        field.name: getattr(RS_LEFT_CAMERA, field.name)
        for field in fields(CameraStreamCfg)
        if field.name != "mask"
    }
    with pytest.raises(ValueError, match="CameraStreamCfg.mask"):
        CameraStreamCfg(**values)


@pytest.mark.parametrize(
    ("stream", "parent"),
    [
        pytest.param(RS_WRIST_CAMERA, "RobotLinkCameraParentCfg", id="link-parent"),
        pytest.param(RS_RIGHT_ON_LEFT_CAMERA, "CameraStreamParentCfg", id="stream-parent"),
    ],
)
def test_an_env_fixed_axes_stream_is_base_parented(stream: CameraStreamCfg, parent: str) -> None:
    with pytest.raises(
        ValueError,
        match=r"CameraStreamCfg.mount_jitter 'env_fixed_axes' jitters a camera fixed in the "
        rf"robot base frame; this stream's parent is a {parent}",
    ):
        stream.replace(mount_jitter="env_fixed_axes")


def test_camera_stream_refuses_an_unknown_mount_jitter() -> None:
    with pytest.raises(
        ValueError, match=r"CameraStreamCfg.mount_jitter 'env_fixed_axis' not recognized"
    ):
        RS_LEFT_CAMERA.replace(mount_jitter="env_fixed_axis")


def test_camera_stream_requires_a_mask_variant() -> None:
    with pytest.raises(ValueError, match="CameraStreamCfg.mask"):
        RS_LEFT_CAMERA.replace(mask=None)


@pytest.mark.parametrize("threshold", [None, 0.0, -1.0, float("nan"), float("inf"), True])
def test_depth_mask_requires_a_finite_positive_threshold(threshold: float | None) -> None:
    with pytest.raises(ValueError, match="DepthCameraMaskCfg.threshold_m"):
        DepthCameraMaskCfg(threshold_m=threshold)


@pytest.mark.parametrize("stream", [None, ""])
def test_camera_parent_requires_a_stream_name(stream: str | None) -> None:
    with pytest.raises(ValueError, match="CameraStreamParentCfg.stream"):
        CameraStreamParentCfg(stream=stream)


# The cell calibrations are measured matrices whose rotations are orthonormal to ~5e-8; a
# pose quaternion holds the nearest rotation, so a pose matches its matrix to that, not exactly.
ORTHONORMAL_ATOL = 1e-6
N = 4

# A center-only rig exercises independent camera parents without a production task.
RS_RIGHT_ALONE_CAMERA = RS_LEFT_CAMERA.replace(camera="center")

# Cover the parent combinations using production records and the center-only fixture.
RIGS: dict[str, dict[str, CameraStreamCfg]] = {
    "left-only": {"left": RS_LEFT_CAMERA},
    "right-only": {"right": RS_RIGHT_ALONE_CAMERA},
    "wrist-only": {"wrist": RS_WRIST_CAMERA},
    "left+wrist": {"left": RS_LEFT_CAMERA, "wrist": RS_WRIST_CAMERA},
    "left+right": {"left": RS_LEFT_CAMERA, "right": RS_RIGHT_ON_LEFT_CAMERA},
    "all-three": {
        "left": RS_LEFT_CAMERA,
        "right": RS_RIGHT_ON_LEFT_CAMERA,
        "wrist": RS_WRIST_CAMERA,
    },
}


class _ArticulationSim:
    """The articulation's simulator side, inert: these graphs only build and reset cameras."""

    def setup(self, node: ArticulationSourceNode) -> None:
        pass

    def read_sim(self, node: ArticulationSourceNode) -> None:
        pass

    def spawn(self, node: ArticulationSourceNode, env_ids: torch.Tensor) -> None:
        pass

    def set_joint_targets(
        self, node: ArticulationSourceNode, q: torch.Tensor, qd: torch.Tensor
    ) -> None:
        pass


def _env(
    env_origins: torch.Tensor | None = None, profile: RobotProfileCfg | None = None
) -> SimpleNamespace:
    """The env fields camera nodes read: the RS profile (or ``profile``), the physics backend,
    the env origins and the scene's sensor registry."""
    profile = RIZON_SHARPA_CELL.profile_cfg if profile is None else profile
    return SimpleNamespace(
        cfg=SimpleNamespace(num_rerenders_on_reset=0),
        device="cpu",
        physics_backend=PhysicsBackend.PHYSX,
        profile=SimpleNamespace(cfg=profile),
        scene=SimpleNamespace(
            env_origins=torch.zeros(N, 3) if env_origins is None else env_origins, sensors={}
        ),
    )


def _build_rig(
    env: SimpleNamespace, cameras: dict[str, CameraStreamCfg]
) -> tuple[Graph, dict[str, CameraSourceNode], ArticulationSourceNode]:
    """The rig's camera nodes after the robot's articulation, in a headless graph."""
    with build("cameras", info=Info(N, "cpu")) as graph:
        tick = Tick()
        noise = external("noise", shape=())
        articulation = ArticulationSourceNodeCfg(
            reset_robots_on_first_only=False,
            robot_cfg=ArticulationCfg(prim_path="/World/envs/env_.*/Robot"),
        ).make(
            env,
            spawn_pos_noise=noise,
            spawn_vel_noise=noise,
            refresh_on=tick.tick,
            sim_io=_ArticulationSim(),
        )
        rig = resolve_camera_rig(PROFILE, cameras, fabric_camera_mounts=(), renderer_cfg=None)
        nodes = rig.make_cameras(env, tick=tick, articulation=articulation)
    return graph, nodes, articulation


def _only_cell(monkeypatch: pytest.MonkeyPatch, keep: set[str]) -> None:
    """Index the RS robot to a cell holding only the ``keep`` cameras."""
    cell = RIZON_SHARPA_CELL.replace(
        cameras={k: v for k, v in RIZON_SHARPA_CELL.cameras.items() if k in keep}
    )
    monkeypatch.setattr(camera_rig, "robot_cell", lambda name: cell)


@pytest.mark.parametrize("only_selected", [False, True], ids=["full-cell", "only-selected-cell"])
@pytest.mark.parametrize("rig", list(RIGS), ids=list(RIGS))
def test_the_six_rigs_build_on_the_rizon_sharpa_cell(
    rig: str, only_selected: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each stream is one node named for it, publishing its own outputs and nothing for an
    absent camera, posed on its declared parent; a cell holding only the selected cameras
    builds the same rig (no phantom camera behind a lone right eye)."""
    cameras = RIGS[rig]
    if only_selected:
        _only_cell(monkeypatch, {stream.camera for stream in cameras.values()})
    graph, nodes, _ = _build_rig(_env(), cameras)
    assert list(nodes) == list(cameras)
    camera_nodes = [
        name for name, node in graph.nodes.items() if isinstance(node, CameraSourceNode)
    ]
    # declaration order is registration order is reset order: a parent resets first
    assert camera_nodes == [camera_node(name) for name in cameras]
    for name, node in nodes.items():
        assert graph.nodes[camera_node(name)] is node
        if cameras[name].camera == "wrist":
            assert node.cfg.parent_link == RIZON_SHARPA_CELL.cameras["wrist"].parent_body
            assert not node.world_parented
        else:
            assert node.cfg.parent_link is None
            assert node.world_parented is isinstance(cameras[name].parent, RobotBaseCameraParentCfg)
        for output in (f"img_{name}_raw", f"mask_{name}", camera_transform_name(name)):
            assert graph.ref(f"{camera_node(name)}.{output}").node is node
        with pytest.raises(GraphError, match=f"has no output 'depth_{name}'"):
            graph.ref(f"{camera_node(name)}.depth_{name}")
    for absent in {"left", "right", "wrist"} - set(cameras):
        assert camera_node(absent) not in graph.nodes


def test_each_camera_carries_its_own_calibration() -> None:
    """World kind: the cell's ``robot_T_cam``; camera kind: ``inv(parent robot_T_cam) @
    robot_T_cam``, derived at build; link kind: the cell's ``parent_T_cam`` on its link. Each
    camera keeps its own K, source resolution and render size."""
    cells = RIZON_SHARPA_CELL.cameras
    cfgs = resolve_camera_rig(
        PROFILE, RIGS["all-three"], fabric_camera_mounts=(), renderer_cfg=None
    ).source_cfgs
    left, right, wrist = cfgs["left"], cfgs["right"], cfgs["wrist"]

    def matrix(pos, quat):
        return transform_from_pose_xyzw(pos, quat)

    left_cell = np.asarray(cells["left"].robot_T_cam).reshape(4, 4)
    center_cell = np.asarray(cells["center"].robot_T_cam).reshape(4, 4)
    np.testing.assert_allclose(
        matrix(left.pos, left.quat_xyzw), left_cell, rtol=0, atol=ORTHONORMAL_ATOL
    )
    np.testing.assert_allclose(
        matrix(right.pos, right.quat_xyzw),
        np.linalg.inv(left_cell) @ center_cell,
        rtol=0,
        atol=ORTHONORMAL_ATOL,
    )
    np.testing.assert_allclose(
        matrix(wrist.pos, wrist.quat_xyzw),
        np.asarray(cells["wrist"].parent_T_cam).reshape(4, 4),
        rtol=0,
        atol=ORTHONORMAL_ATOL,
    )
    assert (left.parent_link, right.parent_link, wrist.parent_link) == (
        None,
        None,
        cells["wrist"].parent_body,
    )
    for name, cell in (("left", "left"), ("right", "center"), ("wrist", "wrist")):
        assert cfgs[name].intrinsic_matrix == cells[cell].intrinsic_matrix
        assert cfgs[name].intrinsics_source_resolution == cells[cell].intrinsics_source_resolution
    assert (wrist.img_width, wrist.img_height) == (160, 100)
    # a right eye alone sits at its own calibration in the base frame
    alone = resolve_camera_rig(
        PROFILE, RIGS["right-only"], fabric_camera_mounts=(), renderer_cfg=None
    ).source_cfgs["right"]
    np.testing.assert_allclose(
        matrix(alone.pos, alone.quat_xyzw), center_cell, rtol=0, atol=ORTHONORMAL_ATOL
    )


def test_collision_boxes_guard_the_fixed_cameras_only() -> None:
    """One fabric collision box per fixed stream at its nominal base-frame pose; the wrist
    camera has none; no cameras, no specs."""
    specs = resolve_camera_rig(
        PROFILE, RIGS["all-three"], fabric_camera_mounts=(), renderer_cfg=None
    ).collision_specs
    assert set(specs) == {"camera_left", "camera_right"}
    cells = RIZON_SHARPA_CELL.cameras
    nominal = specs["camera_right"]["nominal_transform"]
    np.testing.assert_allclose(
        transform_from_pose_xyzw(nominal[:3], nominal[3:]),
        np.asarray(cells["center"].robot_T_cam).reshape(4, 4),
        rtol=0,
        atol=ORTHONORMAL_ATOL,
    )
    assert (
        resolve_camera_rig(
            PROFILE, RIGS["wrist-only"], fabric_camera_mounts=(), renderer_cfg=None
        ).collision_specs
        == {}
    )
    assert (
        resolve_camera_rig(PROFILE, {}, fabric_camera_mounts=(), renderer_cfg=None).collision_specs
        is None
    )


def test_resolved_rig_reuses_calibration_for_sources_and_collision_boxes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rig = camera_rig.resolve_camera_rig(
        PROFILE, RIGS["left+right"], fabric_camera_mounts=(), renderer_cfg=None
    )

    def refuse_second_lookup(name: str) -> None:
        raise AssertionError(f"Resolved camera rig looked up {name!r} again")

    monkeypatch.setattr(camera_rig, "robot_cell", refuse_second_lookup)
    with build("resolved_cameras", info=Info(N, "cpu")):
        nodes = rig.make_cameras(_env(), tick=Tick(), articulation=None)
    assert list(nodes) == ["left", "right"]
    boxes = rig.collision_specs
    assert boxes is not None
    for name, cell_name in (("left", "left"), ("right", "center")):
        link, pos, quat = rig.nominal_poses[name]
        assert link is None
        assert nodes[name].cfg is rig.source_cfgs[name]
        assert boxes[f"camera_{name}"]["nominal_transform"] == (*pos, *quat)
        np.testing.assert_allclose(
            transform_from_pose_xyzw(pos, quat),
            np.asarray(RIZON_SHARPA_CELL.cameras[cell_name].robot_T_cam).reshape(4, 4),
            rtol=0,
            atol=ORTHONORMAL_ATOL,
        )


def test_fixed_camera_obstacles_can_be_explicitly_excluded() -> None:
    cameras = {
        "left": RS_LEFT_CAMERA.replace(fabric_obstacle=False),
        "right": RS_RIGHT_ON_LEFT_CAMERA.replace(fabric_obstacle=True),
    }
    assert set(
        resolve_camera_rig(
            PROFILE, cameras, fabric_camera_mounts=(), renderer_cfg=None
        ).collision_specs
    ) == {"camera_right"}
    assert set(
        resolve_camera_rig(PROFILE, cameras, fabric_camera_mounts=(), renderer_cfg=None).source_cfgs
    ) == {
        "left",
        "right",
    }


def test_mounted_camera_cannot_be_a_fixed_fabric_obstacle() -> None:
    cameras = {"wrist": RS_WRIST_CAMERA.replace(fabric_obstacle=True)}
    with pytest.raises(ValueError, match="wrist.*fabric_obstacle.*link-mounted"):
        resolve_camera_rig(
            PROFILE, cameras, fabric_camera_mounts=(), renderer_cfg=None
        ).collision_specs


def _boxes(
    cameras: dict[str, CameraStreamCfg], mounts: tuple[str, ...]
) -> CameraCollisionSpecs | None:
    return resolve_camera_rig(
        PROFILE, cameras, fabric_camera_mounts=mounts, renderer_cfg=None
    ).collision_specs


def test_unrendered_mounts_are_boxes_at_their_cell_calibration() -> None:
    """A fixed cell camera on the rig that no stream renders gets its own box at the cell's
    robot_T_cam, beside the streams' boxes; mounts alone are a rig of their own."""
    cells = RIZON_SHARPA_CELL.cameras
    specs = _boxes(RIGS["left+wrist"], ("center", "basler_center"))
    assert set(specs) == {"camera_left", "camera_mount_center", "camera_mount_basler_center"}
    for name, cell in (
        ("camera_mount_center", "center"),
        ("camera_mount_basler_center", "basler_center"),
    ):
        nominal = specs[name]["nominal_transform"]
        np.testing.assert_allclose(
            transform_from_pose_xyzw(nominal[:3], nominal[3:]),
            np.asarray(cells[cell].robot_T_cam).reshape(4, 4),
            rtol=0,
            atol=ORTHONORMAL_ATOL,
        )
    assert set(_boxes({}, ("left",))) == {"camera_mount_left"}


@pytest.mark.parametrize("fabric_obstacle", [True, False])
def test_a_mount_a_stream_renders_is_refused(fabric_obstacle: bool) -> None:
    """The stream's fabric_obstacle states its camera's mount, whichever value it holds."""
    cameras = {"left": RS_LEFT_CAMERA.replace(fabric_obstacle=fabric_obstacle)}
    with pytest.raises(ValueError, match="'left', which stream 'left' renders.*fabric_obstacle"):
        _boxes(cameras, ("left",))


@pytest.mark.parametrize(
    ("mounts", "message"),
    [
        (
            ("top",),
            r"names 'top'; the .* cell's fixed cameras are \['basler_center', 'center', 'left'\]",
        ),
        (("wrist",), r"names 'wrist'; the .* cell's fixed cameras"),
        (("center", "center"), "names 'center' twice"),
        (["center"], "must be a tuple of cell camera keys"),
    ],
    ids=["unknown", "link-mounted", "duplicate", "list"],
)
def test_malformed_mounts_are_refused(mounts: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _boxes({}, mounts)


def _rig_refusals() -> list:
    left, right, wrist = RS_LEFT_CAMERA, RS_RIGHT_ON_LEFT_CAMERA, RS_WRIST_CAMERA
    return [
        pytest.param(
            {"left": left.replace(camera="top")},
            r"names cell camera 'top'",
            id="unknown-cell-camera",
        ),
        pytest.param(
            {"left": left, "other": RS_RIGHT_ALONE_CAMERA.replace(camera="left")},
            r"streams 'left' and 'other' both render cell camera 'left'",
            id="one-camera-twice",
        ),
        pytest.param(
            {"right": right},
            r"parent 'left' is not a stream declared before it",
            id="missing-parent",
        ),
        pytest.param(
            {"right": right, "left": left},
            r"parent 'left' is not a stream declared before it",
            id="parent-after-child",
        ),
        pytest.param(
            {"left": left.replace(parent=CameraStreamParentCfg(stream="right")), "right": right},
            r"camera stream 'left': parent 'right' is not a stream declared before it",
            id="cycle",
        ),
        pytest.param(
            {"left": left.replace(parent=CameraStreamParentCfg(stream="left"))},
            r"parent 'left' is not a stream declared before it",
            id="self-parent",
        ),
        pytest.param(
            {
                "left": left,
                "right": right,
                "third": right.replace(
                    camera="wrist",
                    parent=CameraStreamParentCfg(stream="right"),
                    fabric_obstacle=False,
                ),
            },
            r"renders the link-mounted camera 'wrist'",
            id="mounted-camera-with-parent",
        ),
        pytest.param(
            {"wrist": wrist, "left": left.replace(parent=CameraStreamParentCfg(stream="wrist"))},
            r"camera stream 'left': parent 'wrist' is not world-parented",
            id="camera-on-mounted-camera",
        ),
        pytest.param(
            {"left": left.replace(mount_jitter="env_fixed_axes"), "right": right},
            r"camera stream 'right': parent 'left' draws an 'env_fixed_axes' mount, which keeps "
            r"no world pose for a camera to compose on",
            id="camera-on-env-fixed-axes-camera",
        ),
    ]


@pytest.mark.parametrize(("cameras", "match"), _rig_refusals())
def test_rig_refusals_name_the_stream_and_the_rule(
    cameras: dict[str, CameraStreamCfg], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        resolve_camera_rig(PROFILE, cameras, fabric_camera_mounts=(), renderer_cfg=None).source_cfgs


@pytest.mark.parametrize(
    ("cameras", "message"),
    [
        (
            {"left": RS_LEFT_CAMERA.replace(pair_with="right"), "right": RS_RIGHT_ON_LEFT_CAMERA},
            "earlier stream",
        ),
        ({"left": RS_LEFT_CAMERA.replace(pair_with="missing")}, "earlier stream"),
        (
            {"left": RS_LEFT_CAMERA, "right": RS_RIGHT_ON_LEFT_CAMERA.replace(img_width=80)},
            "unequal render sizes",
        ),
        (
            {
                "left": RS_LEFT_CAMERA.replace(data_types=("depth",)),
                "right": RS_RIGHT_ON_LEFT_CAMERA,
            },
            "requires RGB",
        ),
    ],
)
def test_capture_pair_refusals(cameras: dict[str, CameraStreamCfg], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        resolve_camera_rig(PROFILE, cameras, fabric_camera_mounts=(), renderer_cfg=None).source_cfgs


def test_an_equal_size_fixed_and_mounted_pair_is_accepted() -> None:
    cameras = {
        "left": RS_LEFT_CAMERA.replace(img_height=RS_WRIST_CAMERA.img_height),
        "wrist": RS_WRIST_CAMERA.replace(pair_with="left"),
    }
    rig = resolve_camera_rig(PROFILE, cameras, fabric_camera_mounts=(), renderer_cfg=None)
    assert list(rig.source_cfgs) == ["left", "wrist"]


def test_one_stream_cannot_belong_to_two_pairs() -> None:
    from dextrah.envs.kuka_allegro.common import KA_STEREO_CAMERAS

    cameras = {**KA_STEREO_CAMERAS, "third": KA_STEREO_CAMERAS["right"].replace(camera="center")}
    with pytest.raises(ValueError, match="two pairs"):
        resolve_camera_rig(
            "kuka_allegro", cameras, fabric_camera_mounts=(), renderer_cfg=None
        ).source_cfgs


@pytest.mark.parametrize("pair_with", [None, "left"])
def test_pose_parent_does_not_imply_capture_pair(pair_with: str | None) -> None:
    cameras = {
        "left": RS_LEFT_CAMERA,
        "right": RS_RIGHT_ON_LEFT_CAMERA.replace(pair_with=pair_with),
    }
    with build("parented_vision", info=Info(N, "cpu")):
        vision = Vision(
            _env(),
            tick=Tick(),
            rig=resolve_camera_rig(PROFILE, cameras, fabric_camera_mounts=(), renderer_cfg=None),
            articulation=None,
            allow_partial_newton=True,
            texture_curriculum_full_from_start=False,
            num_adr_increments=0,
            adr_increments=external("adr", shape=()),
            robot_shader_subpaths=(),
            table_shader_subpath=RIZON_SHARPA_CELL.world.table_shader_subpath,
            board=None,
            randomize_board_materials=False,
        )
    expected_pairs = [] if pair_with is None else [("img_left_raw", "img_right_raw")]
    assert vision.camera_pairs == expected_pairs
    left, right = vision.cameras["left"], vision.cameras["right"]
    parent_T_right = transform_from_pose_xyzw(right.cfg.pos, right.cfg.quat_xyzw)
    base_T_left = np.asarray(RIZON_SHARPA_CELL.cameras["left"].robot_T_cam).reshape(4, 4)
    base_T_right = np.asarray(RIZON_SHARPA_CELL.cameras["center"].robot_T_cam).reshape(4, 4)
    np.testing.assert_allclose(base_T_left @ parent_T_right, base_T_right, atol=ORTHONORMAL_ATOL)
    assert left.world_parented and not right.world_parented


def test_a_camera_on_a_camera_parented_camera_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """A parent camera must itself be world-parented: a three-deep chain of fixed cameras is
    refused at its third link (KA's cell has three fixed cameras)."""
    cell = RIZON_SHARPA_CELL.replace(
        cameras={**RIZON_SHARPA_CELL.cameras, "top": RIZON_SHARPA_CELL.cameras["center"]}
    )
    monkeypatch.setattr(camera_rig, "robot_cell", lambda name: cell)
    cameras = {
        "left": RS_LEFT_CAMERA,
        "right": RS_RIGHT_ON_LEFT_CAMERA,
        "top": RS_RIGHT_ON_LEFT_CAMERA.replace(
            camera="top", parent=CameraStreamParentCfg(stream="right")
        ),
    }
    with pytest.raises(
        ValueError, match=r"camera stream 'top': parent 'right' is not world-parented"
    ):
        resolve_camera_rig(PROFILE, cameras, fabric_camera_mounts=(), renderer_cfg=None).source_cfgs


def test_a_duplicate_camera_name_is_refused_at_construction() -> None:
    """Stream names are graph node names: a second camera under one name fails the build."""
    env = _env()
    with pytest.raises(GraphError, match=r"left_camera.*already in use"):
        with build("cameras", info=Info(N, "cpu")):
            tick = Tick()
            resolve_camera_rig(
                PROFILE, RIGS["left-only"], fabric_camera_mounts=(), renderer_cfg=None
            ).make_cameras(env, tick=tick, articulation=None)
            resolve_camera_rig(
                PROFILE, RIGS["left-only"], fabric_camera_mounts=(), renderer_cfg=None
            ).make_cameras(env, tick=tick, articulation=None)


# One camera's node fields at the RS left eye's values, a 2x2 frame.
NODE_FIELDS: dict[str, Any] = dict(
    name="left",
    parent_link=None,
    pos=(0.0, 0.0, 0.0),
    quat_xyzw=(0.0, 0.0, 0.0, 1.0),
    data_types=("rgb",),
    img_width=2,
    img_height=2,
    focal_length_mm=10.0,
    horizontal_aperture_mm=10.0,
    intrinsic_matrix=None,
    intrinsics_source_resolution=None,
    depth_clip_far=2.0,
    mask_depth_threshold=1.9,
    lens=PinholeLens(),
    flip="none",
    rand_rot_range_deg=0.0,
    rand_pos_range_m=0.0,
    mount_jitter="parent_euler",
    renderer_cfg=None,
)
K = ((100.0, 0.0, 1.0), (0.0, 100.0, 1.0), (0.0, 0.0, 1.0))


@pytest.mark.parametrize(
    ("override", "match"),
    [
        pytest.param(
            {"intrinsic_matrix": K},
            r"intrinsic_matrix and intrinsics_source_resolution come together "
            r"\(got a K and no source resolution\)",
            id="K-without-resolution",
        ),
        pytest.param(
            {"intrinsics_source_resolution": (2, 2)},
            r"come together \(got no K and a source resolution\)",
            id="resolution-without-K",
        ),
        pytest.param({"flip": "vertical"}, r"flip 'vertical' not recognized", id="rgb-vertical"),
        pytest.param(
            {"data_types": ("depth",), "flip": "vertical"},
            r"flip 'vertical' not recognized",
            id="depth-vertical",
        ),
        pytest.param({"flip": "mirror"}, r"flip 'mirror' not recognized", id="unknown-flip"),
        pytest.param({"data_types": ()}, r"data_types must be non-empty", id="no-modality"),
        pytest.param({"name": ""}, r"name must be a non-empty str", id="no-name"),
        pytest.param(
            {"mount_jitter": "euler"}, r"mount_jitter 'euler' not recognized", id="unknown-jitter"
        ),
        pytest.param(
            {"parent_link": "mount", "mount_jitter": "env_fixed_axes"},
            r"mount_jitter 'env_fixed_axes' jitters a camera fixed in the robot base frame; "
            r"this camera rides the link 'mount'",
            id="env-fixed-axes-on-a-link",
        ),
    ],
)
def test_node_cfg_refusals(override: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        CameraSourceNodeCfg(**{**NODE_FIELDS, **override})


def test_node_cfg_accepts_both_or_neither_intrinsics() -> None:
    CameraSourceNodeCfg(**NODE_FIELDS)
    CameraSourceNodeCfg(
        **{**NODE_FIELDS, "intrinsic_matrix": K, "intrinsics_source_resolution": (2, 2)}
    )


def test_node_cfg_requires_an_explicit_renderer() -> None:
    fields = {key: value for key, value in NODE_FIELDS.items() if key != "renderer_cfg"}
    with pytest.raises(TypeError, match="renderer_cfg"):
        CameraSourceNodeCfg(**fields)


def test_headless_camera_refuses_sensor_setup() -> None:
    with build("headless_camera", info=Info(N, "cpu")):
        node = CameraSourceNodeCfg(**NODE_FIELDS).make(_env(), parent=None, refresh_on=Tick().tick)
    with pytest.raises(ValueError, match="renderer_cfg=None.*sensor setup requires"):
        node.setup_scene()


def test_node_parent_refusals() -> None:
    """The node checks its parent against its kind: a link camera rides the articulation, a
    camera parent is world-parented and draws its mount in its parent's frame, nothing else is
    a parent; an ``env_fixed_axes`` mount is the robot base frame's only."""
    env = _env()
    with build("parents", info=Info(N, "cpu")):
        tick = Tick()
        left = CameraSourceNodeCfg(**NODE_FIELDS).make(env, parent=None, refresh_on=tick.tick)
        right = CameraSourceNodeCfg(**{**NODE_FIELDS, "name": "right"}).make(
            env, parent=left, refresh_on=tick.tick
        )
        with pytest.raises(
            ValueError,
            match=r"camera 'wrist' rides the link 'mount': its parent must be the "
            r"articulation source node \(got NoneType\)",
        ):
            CameraSourceNodeCfg(**{**NODE_FIELDS, "name": "wrist", "parent_link": "mount"}).make(
                env, parent=None, refresh_on=tick.tick
            )
        with pytest.raises(
            ValueError,
            match=r"camera 'third' is parented to camera 'right', which is not "
            r"world-parented",
        ):
            CameraSourceNodeCfg(**{**NODE_FIELDS, "name": "third"}).make(
                env, parent=right, refresh_on=tick.tick
            )
        with pytest.raises(
            ValueError, match=r"camera 'fourth': parent must be None .* \(got SimpleNamespace\)"
        ):
            CameraSourceNodeCfg(**{**NODE_FIELDS, "name": "fourth"}).make(
                env, parent=SimpleNamespace(), refresh_on=tick.tick
            )
        with pytest.raises(
            ValueError,
            match=r"camera 'fifth': mount_jitter 'env_fixed_axes' jitters a camera fixed in the "
            r"robot base frame",
        ):
            CameraSourceNodeCfg(
                **{**NODE_FIELDS, "name": "fifth", "mount_jitter": "env_fixed_axes"}
            ).make(env, parent=left, refresh_on=tick.tick)
        fixed_axes = CameraSourceNodeCfg(
            **{**NODE_FIELDS, "name": "sixth", "mount_jitter": "env_fixed_axes"}
        ).make(env, parent=None, refresh_on=tick.tick)
        with pytest.raises(
            ValueError,
            match=r"camera 'seventh' is parented to camera 'sixth', whose 'env_fixed_axes' "
            r"mount keeps no world pose",
        ):
            CameraSourceNodeCfg(**{**NODE_FIELDS, "name": "seventh"}).make(
                env, parent=fixed_axes, refresh_on=tick.tick
            )


class _Sensor:
    """The Isaac camera: its prototype prim spawned on its own stage (where ``setup_scene``
    authors the measured lens), the sensor's K metadata, blank frames of the stream's size
    for the refresh after a reset, and its pose writes, recorded."""

    def __init__(self, camera_cfg: Any) -> None:
        self.update_latest_camera_pose = camera_cfg.update_latest_camera_pose
        self.render_data_types = tuple(camera_cfg.data_types)
        self.stage = Usd.Stage.CreateInMemory()
        UsdGeom.Camera.Define(self.stage, camera_cfg.spawn.spawn_path).CreateHorizontalApertureAttr(
            camera_cfg.spawn.horizontal_aperture
        )
        self.world_poses: list[dict[str, torch.Tensor]] = []
        frame = (N, camera_cfg.height, camera_cfg.width)
        self.data = SimpleNamespace(
            intrinsic_matrices=torch.zeros(N, 3, 3),
            output={
                "rgb": torch.zeros(*frame, 4, dtype=torch.uint8),
                "depth": torch.zeros(*frame, 1),
            },
        )

    def set_world_poses(
        self,
        *,
        positions: torch.Tensor,
        orientations: torch.Tensor,
        env_ids: torch.Tensor,
        convention: str,
    ) -> None:
        assert convention == "ros"
        self.world_poses.append(
            dict(positions=positions, orientations=orientations, env_ids=env_ids)
        )


class _CameraSim:
    """The cameras' simulator side: a recording ``_Sensor`` per node, keyed by stream name."""

    def __init__(self) -> None:
        self.sensors: dict[str, _Sensor] = {}

    def make_sensor(self, node: CameraSourceNode, camera_cfg: Any) -> _Sensor:
        self.sensors[node.cfg.name] = _Sensor(camera_cfg)
        return self.sensors[node.cfg.name]


@pytest.mark.parametrize(
    ("renderer_type", "mounted_refresh"),
    [("isaac_rtx", False), ("newton_warp", True), ("ovrtx", True)],
)
def test_camera_pose_refresh_reaches_the_sensor(renderer_type: str, mounted_refresh: bool) -> None:
    """Explicit-pose renderers refresh link cameras; reset-only cameras write through."""
    env = _env()
    env.scene.stage = Usd.Stage.CreateInMemory()
    robot_path = "/World/envs/env_0/Robot"
    link = UsdGeom.Xform.Define(env.scene.stage, f"{robot_path}/mount").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(link)
    robot_cfg = ArticulationCfg(prim_path="/World/envs/env_.*/Robot")
    env.scene.articulations = {
        "robot": SimpleNamespace(
            cfg=SimpleNamespace(
                prim_path=robot_cfg.prim_path, spawn=SimpleNamespace(spawn_path=robot_path)
            )
        )
    }
    renderers = DextrahRendererCfg()
    renderer_cfg = {
        "isaac_rtx": renderers.default,
        "newton_warp": renderers.newton_warp,
        "ovrtx": renderers.ovrtx,
    }[renderer_type]
    sim = _CameraSim()
    with build("camera_pose_refresh", info=Info(N, "cpu")):
        tick = Tick()
        noise = external("noise", shape=())
        articulation = ArticulationSourceNodeCfg(
            reset_robots_on_first_only=False, robot_cfg=robot_cfg
        ).make(
            env,
            spawn_pos_noise=noise,
            spawn_vel_noise=noise,
            refresh_on=tick.tick,
            sim_io=_ArticulationSim(),
        )
        left = CameraSourceNodeCfg(**{**NODE_FIELDS, "renderer_cfg": renderer_cfg}).make(
            env, parent=None, refresh_on=tick.tick, sim_io=sim
        )
        right = CameraSourceNodeCfg(
            **{**NODE_FIELDS, "name": "right", "renderer_cfg": renderer_cfg}
        ).make(env, parent=left, refresh_on=tick.tick, sim_io=sim)
        wrist = CameraSourceNodeCfg(
            **{
                **NODE_FIELDS,
                "name": "wrist",
                "parent_link": "mount",
                "renderer_cfg": renderer_cfg,
            },
        ).make(env, parent=articulation, refresh_on=tick.tick, sim_io=sim)
    articulation.bind_scene()
    for node in (left, right, wrist):
        node.setup_scene()
    assert sim.sensors["left"].update_latest_camera_pose is False
    assert sim.sensors["right"].update_latest_camera_pose is False
    assert sim.sensors["wrist"].update_latest_camera_pose is mounted_refresh


def _make_with_sensors(
    env: SimpleNamespace, cameras: dict[str, CameraStreamCfg]
) -> tuple[Graph, dict[str, CameraSourceNode], dict[str, _Sensor]]:
    """A camera-only graph on the RTX renderer (the RS records carry a measured K) whose nodes,
    set up as production sets them up, write their poses to recording sensors."""
    sim = _CameraSim()
    with build("stereo", info=Info(N, "cpu")) as graph:
        rig = resolve_camera_rig(
            PROFILE, cameras, fabric_camera_mounts=(), renderer_cfg=DextrahRendererCfg().default
        )
        nodes = rig.make_cameras(env, tick=Tick(), articulation=None, sim_io=sim)
    for node in nodes.values():
        node.setup_scene()
    return graph, nodes, sim.sensors


def _still(cameras: dict[str, CameraStreamCfg]) -> dict[str, CameraStreamCfg]:
    return {k: v.replace(rand_rot_range_deg=0.0, rand_pos_range_m=0.0) for k, v in cameras.items()}


@pytest.mark.parametrize(
    ("data_types", "mask", "render_data_types"),
    [
        (("rgb",), NoCameraMaskCfg(), ("rgb",)),
        (("rgb", "depth"), NoCameraMaskCfg(), ("rgb", "depth")),
        (("rgb",), DepthCameraMaskCfg(threshold_m=1.9), ("rgb", "depth")),
        (("depth",), NoCameraMaskCfg(), ("depth",)),
    ],
)
def test_sensor_renders_policy_modalities_and_mask_depth(
    data_types: tuple[str, ...],
    mask: NoCameraMaskCfg | DepthCameraMaskCfg,
    render_data_types: tuple[str, ...],
) -> None:
    stream = RS_LEFT_CAMERA.replace(data_types=data_types, mask=mask)
    graph, nodes, sensors = _make_with_sensors(_env(), {"left": stream})
    sensor = sensors["left"]
    assert sensor.render_data_types == render_data_types
    # Only requested sensor products exist; an unnecessary depth read must fail.
    sensor.data.output = {name: sensor.data.output[name] for name in render_data_types}
    if "depth" in render_data_types:
        sensor.data.output["depth"].fill_(2.5)
    graph.reset(None)
    node = nodes["left"]
    if "rgb" in data_types:
        assert node.img_left_raw.dtype == torch.uint8
    if "depth" in data_types:
        torch.testing.assert_close(
            node.depth_left, torch.full_like(node.depth_left, stream.depth_clip_far)
        )
    if isinstance(mask, DepthCameraMaskCfg):
        torch.testing.assert_close(node.mask_left, torch.ones_like(node.mask_left))


@pytest.mark.parametrize("threshold_m", [0.6, 1.5])
def test_stream_mask_cutoff_reaches_rendered_background_mask(threshold_m: float) -> None:
    stream = RS_LEFT_CAMERA.replace(mask=DepthCameraMaskCfg(threshold_m=threshold_m))
    graph, nodes, sensors = _make_with_sensors(_env(), {"left": stream})
    depth = sensors["left"].data.output["depth"]
    depth[:, :, : stream.img_width // 2] = 0.5
    depth[:, :, stream.img_width // 2 :] = 1.0
    graph.reset(None)
    mask = nodes["left"].mask_left
    assert not mask[:, :, :, : stream.img_width // 2].any()
    expected_right = 1.0 if threshold_m < 1.0 else 0.0
    assert (mask[:, :, :, stream.img_width // 2 :] == expected_right).all()


def _matrices(poses: torch.Tensor) -> np.ndarray:
    """(k, 7) poses (x, y, z, qx, qy, qz, qw) as (k, 4, 4) float64 transforms."""
    return np.stack([transform_from_pose_xyzw(row[:3], row[3:]) for row in poses.double().numpy()])


@pytest.mark.parametrize("jitter", [False, True], ids=["nominal", "jittered"])
def test_a_stereo_reset_composes_the_right_eye_on_this_resets_left_eye(jitter: bool) -> None:
    """Non-contiguous reset ids on offset env origins: each eye's published transform is
    env-local and its sensor pose is that plus the env origin; unreset rows keep their pose;
    the right eye sits on the left eye of THIS reset — at the cell's camera-in-camera pose
    without jitter, within its own 3 mm (and three 2 deg Euler offsets) of it with jitter: a
    stale parent pose would be off by up to the left eye's 3 cm."""
    torch.manual_seed(0)
    np.random.seed(0)
    origins = torch.arange(N * 3, dtype=torch.float32).reshape(N, 3) * 2.5
    cameras = RIGS["left+right"]
    if not jitter:
        cameras = _still(cameras)
    graph, nodes, sensors = _make_with_sensors(_env(origins), cameras)
    graph.reset(None)
    for name, node in nodes.items():
        # setup_scene authored the measured lens; the first reset wrote it to the sensor metadata
        prim = sensors[name].stage.GetPrimAtPath(f"/World/envs/env_0/Camera_{name}")
        assert prim.GetAttribute("omni:lensdistortion:model").Get() == "opencvPinhole"
        assert (sensors[name].data.intrinsic_matrices[:, 2, 2] == 1.0).all()
    before = {
        name: getattr(node, camera_transform_name(name)).clone() for name, node in nodes.items()
    }
    ids = torch.tensor([0, 2])
    graph.reset(ids)
    poses = {}
    for name, node in nodes.items():
        transform = getattr(node, camera_transform_name(name))
        written = sensors[name].world_poses[-1]
        torch.testing.assert_close(written["positions"], transform[ids, :3] + origins[ids])
        torch.testing.assert_close(written["orientations"], transform[ids, 3:])
        torch.testing.assert_close(transform[[1, 3]], before[name][[1, 3]], rtol=0, atol=0)
        poses[name] = transform[ids].double().numpy()
    cells = RIZON_SHARPA_CELL.cameras
    nominal = np.linalg.inv(np.asarray(cells["left"].robot_T_cam).reshape(4, 4)) @ np.asarray(
        cells["center"].robot_T_cam
    ).reshape(4, 4)
    for row in range(len(ids)):
        left = transform_from_pose_xyzw(poses["left"][row, :3], poses["left"][row, 3:])
        right = transform_from_pose_xyzw(poses["right"][row, :3], poses["right"][row, 3:])
        local = np.linalg.inv(left) @ right
        offset = np.linalg.inv(nominal) @ local
        angle = np.degrees(np.linalg.norm(R.from_matrix(offset[:3, :3]).as_rotvec()))
        shift = np.abs(local[:3, 3] - nominal[:3, 3]).max()
        if jitter:
            assert angle <= 6.0 + 1e-3 and shift <= 0.003 + 1e-5
            assert angle > 1e-3 and shift > 1e-6
        else:
            assert angle < 1e-4 and shift < 1e-5


@pytest.mark.parametrize("jitter", [False, True], ids=["nominal", "jittered"])
def test_a_translated_rotated_base_carries_both_eyes(jitter: bool) -> None:
    """On a base moved and turned off the identity, a reset of non-contiguous ids publishes the
    left eye at ``base @ robot_T_left`` and the right eye at ``base @ robot_T_center``
    (env-local), with each sensor written that pose plus the env origin — the expectations
    composed here with numpy from the cell records, not through the node. Jittered, the left
    eye stays within its 3 deg / 3 cm of that pose in the base frame and the right eye within
    its own 2 deg / 3 mm of its nominal pose on the left eye; a missing or doubled base would
    be 30 deg and decimeters off. The nominal pose before any reset already carries the base."""
    torch.manual_seed(0)
    np.random.seed(0)
    base_pos = (0.4, -0.3, 0.9)
    base_quat = tuple(R.from_euler("xyz", (10.0, -5.0, 30.0), degrees=True).as_quat())
    profile = RIZON_SHARPA_CELL.profile_cfg.replace(
        robot_base_pos=base_pos, robot_base_rot=base_quat
    )
    origins = torch.arange(N * 3, dtype=torch.float32).reshape(N, 3) * 2.5
    cameras = RIGS["left+right"] if jitter else _still(RIGS["left+right"])
    graph, nodes, sensors = _make_with_sensors(_env(origins, profile), cameras)

    cells = RIZON_SHARPA_CELL.cameras
    base = transform_from_pose_xyzw(base_pos, base_quat)
    robot_T = {
        name: np.asarray(cells[cell].robot_T_cam).reshape(4, 4)
        for name, cell in (("left", "left"), ("right", "center"))
    }
    expected = {name: base @ robot_T[name] for name in nodes}
    for name, node in nodes.items():
        pos, quat = node.nominal_env_pose()
        np.testing.assert_allclose(
            transform_from_pose_xyzw(pos, quat), expected[name], rtol=0, atol=ORTHONORMAL_ATOL
        )

    graph.reset(None)
    before = {
        name: getattr(node, camera_transform_name(name)).clone() for name, node in nodes.items()
    }
    np.testing.assert_allclose(
        _matrices(before["left"]), np.broadcast_to(expected["left"], (N, 4, 4)), rtol=0, atol=1e-5
    )
    ids = torch.tensor([1, 3])
    graph.reset(ids)
    published = {}
    for name, node in nodes.items():
        transform = getattr(node, camera_transform_name(name))
        written = sensors[name].world_poses[-1]
        torch.testing.assert_close(written["env_ids"], ids, rtol=0, atol=0)
        world = _matrices(torch.cat((written["positions"], written["orientations"]), dim=1))
        env_local = _matrices(transform[ids])
        np.testing.assert_allclose(world[:, :3, :3], env_local[:, :3, :3], rtol=0, atol=1e-6)
        np.testing.assert_allclose(
            world[:, :3, 3], env_local[:, :3, 3] + origins[ids].double().numpy(), rtol=0, atol=1e-5
        )
        torch.testing.assert_close(transform[[0, 2]], before[name][[0, 2]], rtol=0, atol=0)
        published[name] = env_local

    def offset(nominal: np.ndarray, actual: np.ndarray) -> tuple[float, float]:
        """The rotation (deg, largest Euler xyz offset) and translation (m, largest axis) of
        ``actual`` from ``nominal``, both in ``nominal``'s parent frame."""
        euler = R.from_matrix(actual[:3, :3] @ nominal[:3, :3].T).as_euler("xyz", degrees=True)
        return float(np.abs(euler).max()), float(np.abs(actual[:3, 3] - nominal[:3, 3]).max())

    for row in range(len(ids)):
        left, right = published["left"][row], published["right"][row]
        left_angle, left_shift = offset(robot_T["left"], np.linalg.inv(base) @ left)
        right_angle, right_shift = offset(
            np.linalg.inv(robot_T["left"]) @ robot_T["right"], np.linalg.inv(left) @ right
        )
        if jitter:
            assert left_angle <= 3.0 * 3 + 1e-3 and left_shift <= 0.03 + 1e-5
            assert right_angle <= 2.0 * 3 + 1e-3 and right_shift <= 0.003 + 1e-5
            assert left_shift > 1e-6 and right_shift > 1e-6
        else:
            np.testing.assert_allclose(left, expected["left"], rtol=0, atol=1e-5)
            np.testing.assert_allclose(right, expected["right"], rtol=0, atol=1e-5)


def test_an_env_fixed_axes_mount_lands_on_the_foveated_training_draw() -> None:
    """On a base moved and turned off the identity, an ``env_fixed_axes`` reset of
    non-contiguous ids writes the sensor exactly the pose the foveated training camera draws
    for the same random numbers: ``jittered_mount_poses`` about the cell mount's env-local
    pose (composed in float64 on the base, then float32) at each env's origin. The published
    transform is that pose env-local; unreset rows keep theirs."""
    base_pos = (0.4, -0.3, 0.9)
    base_quat = tuple(R.from_euler("xyz", (10.0, -5.0, 30.0), degrees=True).as_quat())
    profile = RIZON_SHARPA_CELL.profile_cfg.replace(
        robot_base_pos=base_pos, robot_base_rot=base_quat
    )
    origins = torch.arange(N * 3, dtype=torch.float32).reshape(N, 3) * 2.5
    stream = RS_LEFT_CAMERA.replace(mount_jitter="env_fixed_axes")
    camera = RIZON_SHARPA_CELL.cameras[stream.camera]
    assert isinstance(camera, FixedCameraCfg)
    graph, nodes, sensors = _make_with_sensors(_env(origins, profile), {"left": stream})
    graph.reset(None)
    transform = nodes["left"].camera_left_transform
    before = transform.clone()

    ids = torch.tensor([1, 3])
    torch.manual_seed(7)
    graph.reset(ids)

    record = fixed_camera_params(camera)
    position, quat_xyzw = base_to_env_pose_xyzw(
        torch.tensor(record.pos, dtype=torch.float64),
        torch.tensor(record.quat_xyzw, dtype=torch.float64),
        torch.tensor(base_pos, dtype=torch.float64),
        torch.tensor(base_quat, dtype=torch.float64),
    )
    torch.manual_seed(7)
    expected_pos, expected_quat = jittered_mount_poses(
        (origins + position.to(torch.float32))[ids],
        quat_xyzw.to(torch.float32),
        stream.rand_pos_range_m,
        stream.rand_rot_range_deg,
    )
    written = sensors["left"].world_poses[-1]
    torch.testing.assert_close(written["env_ids"], ids, rtol=0, atol=0)
    torch.testing.assert_close(written["positions"], expected_pos, rtol=0, atol=0)
    torch.testing.assert_close(written["orientations"], expected_quat, rtol=0, atol=0)
    torch.testing.assert_close(transform[ids, :3], expected_pos - origins[ids], rtol=0, atol=0)
    torch.testing.assert_close(transform[ids, 3:], expected_quat, rtol=0, atol=0)
    torch.testing.assert_close(transform[[0, 2]], before[[0, 2]], rtol=0, atol=0)
    assert not torch.allclose(transform[ids], before[ids])
    with pytest.raises(RuntimeError, match=r"camera 'left': no world pose"):
        nodes["left"].world_pose


def test_a_camera_on_a_randomized_parent_is_randomized_and_refuses_adopt() -> None:
    """A swap may adopt a camera only when no reset moves it: its own jitter or its parent
    camera's (the right eye moves with the left one even at zero bounds of its own)."""
    still = _still(RIGS["left+right"])
    moving_parent = {**still, "left": RIGS["left+right"]["left"]}
    for cameras, randomized in ((still, False), (moving_parent, True)):
        with build("adopt", info=Info(N, "cpu")):
            nodes = resolve_camera_rig(
                PROFILE, cameras, fabric_camera_mounts=(), renderer_cfg=None
            ).make_cameras(_env(), tick=Tick(), articulation=None)
        assert nodes["right"].randomized is randomized
        if randomized:
            with pytest.raises(RuntimeError, match=r"live-pose read-back not implemented"):
                nodes["right"].adopt()
    with pytest.raises(RuntimeError, match=r"camera 'right': no world pose"):
        nodes["right"].world_pose
